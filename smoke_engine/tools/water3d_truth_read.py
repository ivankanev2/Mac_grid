#!/usr/bin/env python3
"""Reader of the ground truth Water3DRun --truth writes (plan step 15, 2026-11-26).

Python's standard library only (numpy is used when it is installed, as in Houdini's Python), so it runs on any machine:

    python3 tools/water3d_truth_read.py summary OUT          what run.json says, the arrays and their shapes
    python3 tools/water3d_truth_read.py check OUT [FRAME]    re-derives, from the files alone, the flow through every x
                                                              section, the divergence, the cell-centred copy and (with a
                                                              state file of the frame) the ink and particles per cell;
                                                              prints one TRUTH_PY line (tools/check_all.sh)

As a module:  load_npy(path) -> numpy array (numpy) or Grid (stdlib: .shape, .data flat array, .at(*index));
              load_state(path) -> header dict and a flat array of 8 float32 per particle (x y z u v w ink0 ink1).
Layout and units: run.json "arrays" and "grid", and tools/water3d_truth.h.
"""
import array
import ast
import json
import math
import os
import struct
import sys

try:
    import numpy as np
except ImportError:  # the standard-library path
    np = None

CODES = {'<f4': 'f', '<u2': 'H', '|u1': 'B', '<f8': 'd', '<i4': 'i', '<u4': 'I'}


class Grid:
    """An array read without numpy: shape and the flat data in C order (last index fastest)."""

    def __init__(self, descr, shape, data):
        self.descr, self.shape, self.data = descr, tuple(shape), data
        self.strides = []
        s = 1
        for n in reversed(self.shape):
            self.strides.insert(0, s)
            s *= n

    def at(self, *idx):
        return self.data[sum(i * s for i, s in zip(idx, self.strides))]


def read_npy_header(f):
    if f.read(6) != b'\x93NUMPY':
        raise ValueError('not a .npy file')
    major = f.read(1)[0]
    f.read(1)
    hl = struct.unpack('<H', f.read(2))[0] if major == 1 else struct.unpack('<I', f.read(4))[0]
    d = ast.literal_eval(f.read(hl).decode('latin1'))
    if d.get('fortran_order'):
        raise ValueError('fortran order')
    return d['descr'], tuple(d['shape'])


def load_npy(path, use_numpy=True):
    if np is not None and use_numpy:
        return np.load(path)
    with open(path, 'rb') as f:
        descr, shape = read_npy_header(f)
        a = array.array(CODES[descr])
        a.frombytes(f.read())
    if sys.byteorder != 'little' and a.itemsize > 1:
        a.byteswap()
    n = 1
    for s in shape:
        n *= s
    if len(a) != n:
        raise ValueError('%s: %d items for shape %s' % (path, len(a), shape))
    return Grid(descr, shape, a)


def load_state(path):
    """state/state_NNNNNN.w3d (v2): header dict and a flat float32 array of 8 per particle."""
    with open(path, 'rb') as f:
        h = f.read(128)
        if h[:8] != b'W3DSTATE':
            raise ValueError('not a state file')
        version, hb, count, frame, nx, ny, nz, fpp, flags = struct.unpack_from('<IIQiiiiII', h, 8)
        t, ft, fi, pv = struct.unpack_from('<dddd', h, 48)
        cell = struct.unpack_from('<f', h, 80)[0]
        tank = struct.unpack_from('<fff', h, 84)
        origin = struct.unpack_from('<fff', h, 96)
        rec = array.array('f')
        rec.frombytes(f.read())
    if sys.byteorder != 'little':
        rec.byteswap()
    if len(rec) != count * fpp:
        raise ValueError('state file length')
    return dict(version=version, count=count, frame=frame, nx=nx, ny=ny, nz=nz, floats=fpp, time=t, frame_time=ft,
                interval=fi, particle_volume=pv, cell=cell, tank=tank, origin=origin), rec


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def summary(out):
    run = json.load(open(os.path.join(out, 'truth', 'run.json')))
    g = run['grid']
    print('scene %s, grid %d x %d x %d, dx %s m, origin %s m, tank %s m' % (run['scene']['name'], g['nx'], g['ny'], g['nz'], g['dx_m'], g['origin_m'], g['tank_interior_m']))
    print('frames %d at %s s, backend %s, git %s dirty=%s' % (run['time']['frames'], run['time']['frame_interval_s'], run['backend']['name'],
                                                             run['git'].get('head'), run['git'].get('dirty')))
    for name, a in run['arrays'].items():
        print('  %-24s %-4s %-22s %-6s %s' % (name, a['dtype'], tuple(a['shape']), a['units'], a['where']))
    print('complete:', run.get('complete'))


def check(out, frame=None):
    tdir = os.path.join(out, 'truth')
    run = json.load(open(os.path.join(tdir, 'run.json')))
    g = run['grid']
    nx, ny, nz, bt = g['nx'], g['ny'], g['nz'], g['border_cells']
    # the float32 values the solver holds (run.json writes them with 9 digits: exact once rounded back to float32)
    dx = f32(g['dx_m'])
    ox, oy, oz = (f32(v) for v in g['origin_m'])
    frames = sorted(d for d in os.listdir(os.path.join(tdir, 'frames')) if d.isdigit())
    fname = ('%06d' % int(frame)) if frame is not None else frames[-1]
    fdir = os.path.join(tdir, 'frames', fname)
    res = {'frame': int(fname)}
    have = lambda n: os.path.exists(os.path.join(fdir, n + '.npy'))
    arrays_ok = 1
    for name, a in run['arrays'].items():
        if not name.startswith('frames/'):
            continue
        n = name.split('/')[-1]
        if have(n):
            with open(os.path.join(fdir, n + '.npy'), 'rb') as f:
                descr, shape = read_npy_header(f)
            if descr != a['dtype'] or list(shape) != a['shape']:
                arrays_ok = 0
    res['arrays_ok'] = arrays_ok
    U = V = W = None
    if have('u'):
        U, V, W = (load_npy(os.path.join(fdir, n + '.npy'), False).data for n in ('u', 'v', 'w'))
    def opened(n, count):
        p = os.path.join(tdir, 'grid', n + '.npy')
        return load_npy(p, False).data if os.path.exists(p) else array.array('f', [1.0]) * count
    nu_, nv_, nw_ = (nx + 1) * ny * nz, nx * (ny + 1) * nz, nx * ny * (nz + 1)
    iu = lambda i, j, k: i + (nx + 1) * (j + ny * k)
    iv = lambda i, j, k: i + nx * (j + (ny + 1) * k)
    iw = lambda i, j, k: i + nx * (j + ny * k)
    ic = iw
    # the flow through every x section between the inlet and the outlet face, against the set rate
    rec_t = None
    for line in open(os.path.join(tdir, 'frames.jsonl')):
        r = json.loads(line)
        if r['frame'] == int(fname):
            rec_t = r['time_s']
    res['time_s'] = rec_t
    if U is not None:
        # the pressure solve's face weights: the open fraction, 0 at or below 1e-3
        OU, OV, OW = ([0.0 if x <= 1e-3 else min(1.0, x) for x in opened(n, c)] for n, c in (('open_u', nu_), ('open_v', nv_), ('open_w', nw_)))
        inlet = run.get('inlet', {})
        if inlet.get('present') and rec_t is not None and rec_t >= float(inlet.get('ramp_s', 0)) - 1e-9:
            q = float(inlet['set_flow_rate_m3_s'])
            ratios = []
            for i in range(bt + 1, nx - bt):
                s = 0.0
                for k in range(bt, nz - bt):
                    base = (nx + 1) * ny * k
                    for j in range(bt, ny - bt):
                        m = i + (nx + 1) * j + base
                        s += OU[m] * U[m]
                ratios.append(s * dx * dx / q)
            res['flux_ratio_min'] = min(ratios)
            res['flux_ratio_max'] = max(ratios)
        if have('flags'):
            F = load_npy(os.path.join(fdir, 'flags.npy'), False).data
            dmax = 0.0
            for k in range(nz):
                for j in range(ny):
                    for i in range(nx):
                        c = ic(i, j, k)
                        if not (F[c] & 1) or (F[c] & 16):
                            continue
                        d = (OU[iu(i + 1, j, k)] * U[iu(i + 1, j, k)] - OU[iu(i, j, k)] * U[iu(i, j, k)] +
                             OV[iv(i, j + 1, k)] * V[iv(i, j + 1, k)] - OV[iv(i, j, k)] * V[iv(i, j, k)] +
                             OW[iw(i, j, k + 1)] * W[iw(i, j, k + 1)] - OW[iw(i, j, k)] * W[iw(i, j, k)]) / dx
                        if abs(d) > dmax:
                            dmax = abs(d)
            res['div_max_1_s'] = dmax
        if have('vel_cc'):
            C = load_npy(os.path.join(fdir, 'vel_cc.npy'), False).data
            bad = 0
            for k in range(nz):
                for j in range(ny):
                    for i in range(nx):
                        c = 3 * ic(i, j, k)
                        if C[c] != f32(0.5 * f32(U[iu(i, j, k)] + U[iu(i + 1, j, k)])) or \
                           C[c + 1] != f32(0.5 * f32(V[iv(i, j, k)] + V[iv(i, j + 1, k)])) or \
                           C[c + 2] != f32(0.5 * f32(W[iw(i, j, k)] + W[iw(i, j, k + 1)])):
                            bad += 1
            res['cc_mismatch'] = bad
    # ink and particles per cell rebinned from the frame's state file
    spath = os.path.join(out, 'state', 'state_%s.w3d' % fname)
    if have('ink') and os.path.exists(spath):
        h, rec = load_state(spath)
        ncell = nx * ny * nz
        s0 = [0.0] * ncell
        s1 = [0.0] * ncell
        cnt = [0] * ncell
        fl = math.floor
        tot0 = tot1 = 0.0
        for q in range(0, len(rec), 8):
            i = min(max(int(fl((rec[q] + ox) / dx)), 0), nx - 1)
            j = min(max(int(fl((rec[q + 1] + oy) / dx)), 0), ny - 1)
            k = min(max(int(fl((rec[q + 2] + oz) / dx)), 0), nz - 1)
            c = i + nx * (j + ny * k)
            s0[c] += rec[q + 6]
            s1[c] += rec[q + 7]
            cnt[c] += 1
            tot0 += rec[q + 6]
            tot1 += rec[q + 7]
        I = load_npy(os.path.join(fdir, 'ink.npy'), False).data
        N = load_npy(os.path.join(fdir, 'count.npy'), False).data
        bad_ink = bad_n = 0
        for c in range(ncell):
            if N[c] != min(cnt[c], 65535):
                bad_n += 1
            w0 = f32(s0[c] / cnt[c]) if cnt[c] else 0.0
            w1 = f32(s1[c] / cnt[c]) if cnt[c] else 0.0
            if I[c] != w0 or I[ncell + c] != w1:
                bad_ink += 1
        res['state_particles'] = h['count']
        res['count_mismatch'] = bad_n
        res['ink_mismatch'] = bad_ink
        res['ink_total_particles'] = tot0 + tot1
        res['ink_total_cells'] = sum(I[c] * N[c] + I[ncell + c] * N[c] for c in range(ncell))
    print('TRUTH_PY ' + ' '.join('%s=%s' % (k, ('%.7g' % v) if isinstance(v, float) else v) for k, v in res.items()))
    return 0


def main(argv):
    if len(argv) < 3 or argv[1] not in ('summary', 'check'):
        print(__doc__)
        return 2
    if argv[1] == 'summary':
        summary(argv[2])
        return 0
    return check(argv[2], argv[3] if len(argv) > 3 else None)


if __name__ == '__main__':
    sys.exit(main(sys.argv))
