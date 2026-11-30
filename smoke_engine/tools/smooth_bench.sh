#!/bin/bash
# smooth_bench.sh: smooth (laminar, vortex-free) flows with exact or published answers, run at two settings, one
# results table (plan step 12, 2026-11-24).  Product: the stated accuracy of the simulator's velocities for smooth flow.
#
#   tools/smooth_bench.sh            the whole benchmark (about 55 minutes on the graphics card alone)
#   tools/smooth_bench.sh --gate     the rows tools/check_all.sh adds (about 12 minutes): method pass/fail where the
#                                    physics passes, guards where it does not (a finding), production guards, each with a
#                                    deliberate error that must fail; flows the gate already covers keep their own rows
#                                    (8i duct profile, 8r Taylor-Green, 8s-8v plate flow and start-up, 8e rest, 8g/8h books)
#   --out DIR  (default: a new /tmp/water3d-smooth.XXXXXX)
#
# Settings.  METHOD: 100 x water (unless a flow says otherwise), 5 ms step cap: the solver's own damping (about 2-3 x
# water at these speeds, plan step 10) is a few per cent of the set viscosity and the viscosity-then-pressure
# splitting (about dt x the pressure gradient at a wall, step 11) is a quarter of the production one.  It answers "is the
# physics implemented correctly".  PRODUCTION: water (1e-6 m^2/s), 2 mm cells, 20 ms step cap, about 2 cm/s, APIC: what
# the dataset uses.  It answers "how accurate are the dataset's velocities"; its rows are regression guards
# (measured value + spread), not physics limits.
#
# Flows (exact answer or published result; Water3DRun's summary lines):
#   F1 duct   developed laminar flow in the 100 x 100 mm duct (channel without plates, started with the developed flow):
#             profile against White eq. 3-48 (PROFILE), pressure gradient against the exact f Re = 56.908 (DUCT_DP)
#   F2 plates plane Poiseuille flow between two SDF plates at 0 / 30 / 60 deg (slot; method from rest as gate row 8s,
#             production started with the exact parabola: is it kept?) (SLOT_STEADY)
#   F3 start  Stokes' first problem at the plates with the flow rate held (slot start-up, 1D exact solution) (SLOT_STARTUP)
#   F4 entry  flat inlet developing between two plates: the development length against Durst, Ray, Unsal and Bayoumi
#             2005 (J. Fluids Eng. 127, 1154), L/H = [0.631^1.6 + (0.0442 Re_H)^1.6]^(1/1.6), max error 4.16 % of
#             their own simulations (published, not exact) (SLOT_ENTRANCE)
#   F5 TG     decaying Taylor-Green vortices in a closed box: energy exp(-4 nu (pi/a)^2 t) (TG)
#   F6 vortex Taylor's vortex carried by a uniform flow against the same vortex standing: E = (t0/(t0+t))^2 (VORTEX)
#   F7 rest   the full channel with its plates at rest: speed 0, pressure rho g (H - y) (CHANNEL, REST_P)
#   F8 books  conservation in the production channel with plates: delivered = Q (t - T/2), out = in (FLOW)
# Limits: reports/step12-smooth-benchmarks-2026-11-24.md (written down before the results).
set -u
cd "$(dirname "$0")/.." || exit 2
W=build/Water3DRun
MODE=full; OUT=""; KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --gate) MODE=gate ;;
    --out) OUT="$2"; shift ;;
    --keep) KEEP=1 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
[ -n "$OUT" ] || OUT=$(mktemp -d /tmp/water3d-smooth.XXXXXX)
mkdir -p "$OUT"
T0=$(date +%s)
run() { local tag=$1; shift; $W "$@" --state 0 --pictures 0 --quiet 1 --out "$OUT/$tag" > "$OUT/$tag.log" 2>&1; }   # folders are small (no state, no pictures); the table reads frames.txt
R=3; [ "$MODE" = gate ] && R=1      # card runs of a production case (run-to-run spread)
echo "smooth-flow benchmark ($MODE), $(date '+%F %T'), logs in $OUT"

MET="--viscosity-x 100 --dt-max 0.005"
FULL=0; [ "$MODE" = full ] && FULL=1
# F1 duct (the developed flow from the start; profile, pressure gradient, flow through every section, wall splitting).
# Method as is and with the density projection off (a numerical device: it moves the flow along a conduit, see the report).
DU="--scene channel --plates 0 --inlet 1 --start-flow 1 --profile-check 1 --profile-from 1 --dp-check 1 --check-from 1 --flux-x 1 --split-check 1"
if [ $FULL -eq 1 ]; then
  run f1_m $DU $MET --time 10 --fps 30
  run f1_m_dp0 $DU $MET --time 10 --fps 30 --density-projection 0
else
  run f1_m_dp0 $DU $MET --time 3 --fps 30 --density-projection 0
fi
run f1_m_brk $DU $MET --time 2 --fps 30 --density-projection 0 --break visc_half
for r in $(seq 1 $R); do run f1_p_$r $DU --time 4 --fps 10; done
run f1_p_brk $DU --time 4 --fps 10 --break flat_profile
if [ $FULL -eq 1 ]; then
  run f1_p_dp0 $DU --time 4 --fps 10 --density-projection 0
  run f1_p_cpu $DU --time 2 --fps 10 --backend cpu --set TANK=0.2,0.1,0.1
  run f1_p_gpu200 $DU --time 2 --fps 10 --set TANK=0.2,0.1,0.1
  run f1_p_cpu_dp0 $DU --time 2 --fps 10 --backend cpu --set TANK=0.2,0.1,0.1 --density-projection 0
  run f1_p_gpu200_dp0 $DU --time 2 --fps 10 --set TANK=0.2,0.1,0.1 --density-projection 0
fi

# F2 plate flow.  Method = gate row 8s (from rest, 100 x water, 5 ms); production: water, 20 ms, started with the exact
# parabola (is it kept?), a 500 mm slot so the water the inlet brings (developed by the solver, not the parabola: see F4's
# far profile) has not reached the window (230-270 mm from the mouth) by 4.5 s.
SLP="--scene slot --slot-parabola 1 --slot-len-mm 500 --time 4.5 --fps 20 --slot-from 1 --split-check 1 --check-from 1"
if [ $FULL -eq 1 ]; then
  for a in 0 30 60; do run f2_m_$a --scene slot $MET --time 9 --fps 20 --slot-from 3 --slot-angle $a --split-check 1 --check-from 3; done
  run f2_m_dp0_30 --scene slot $MET --time 9 --fps 20 --slot-from 3 --slot-angle 30 --density-projection 0
  run f2_m_cpu_30 --scene slot $MET --time 9 --fps 20 --slot-from 3 --slot-angle 30 --backend cpu
  run f2_s20_0 --scene slot --viscosity-x 100 --time 9 --fps 20 --slot-from 3 --slot-angle 0 --split-check 1 --check-from 3
fi
for a in 0 30 60; do for r in $(seq 1 $R); do run f2_p_${a}_$r $SLP --slot-angle $a; done; done
run f2_p_30_brk $SLP --slot-angle 30 --break friction_free_mirror
[ $FULL -eq 1 ] && run f2_p_cpu_30 $SLP --slot-angle 30 --backend cpu

# F3 start-up (method = gate row 8u; production: water, 20 ms; gate row 8u carries it as INFO)
SU="--scene slot --slot-start 1 --slot-gap-mm 40 --slot-speed 0.01"
if [ $FULL -eq 1 ]; then
  for a in 0 30 60; do run f3_m_$a $SU --slot-angle $a $MET --time 2.3 --fps 50 --slot-windows 0.1,0.4,0.4,0.8; done
  for r in 2 3; do run f3_m_30_r$r $SU --slot-angle 30 $MET --time 2.3 --fps 50 --slot-windows 0.1,0.4,0.4,0.8; done
  run f3_m_cpu_30 $SU --slot-angle 30 $MET --time 2.3 --fps 50 --slot-windows 0.1,0.4,0.4,0.8 --backend cpu
  for a in 0 60; do run f3_p_$a $SU --slot-angle $a --time 7.5 --fps 10 --slot-windows 2,3,4,5; done
  for r in $(seq 1 $R); do run f3_p_30_$r $SU --slot-angle 30 --time 7.5 --fps 10 --slot-windows 2,3,4,5; done
  run f3_p_cpu_30 $SU --slot-angle 30 --time 7.5 --fps 10 --slot-windows 2,3,4,5 --backend cpu
fi

# F4 entrance (0 deg, flat inlet right at the mouth: plenum 0; an odd number of cells across the gap puts a face row on
# the centre line).  Method: gap 82 mm (41 cells), 2 cm/s, 100 x water: Re_H = 16.4, Durst 86 mm.  Production: gap 22 mm
# (11 cells), water: Re_H = 440, Durst 429 mm, so the slot is 700 mm long.  The length is read from the centre line over
# the section's own mean speed (SLOT_ENTRANCE L99_shape): the density projection moves the flow along the slot.
EN="--scene slot --slot-angle 0 --slot-plenum-mm 0 --slot-parabola 1 --slot-entrance 1 --split-check 1"
ENM="$EN --slot-gap-mm 82 --slot-len-mm 400 $MET --fps 10"
ENP="$EN --slot-gap-mm 22 --slot-len-mm 700 --time 45 --fps 5 --slot-from 35 --check-from 35"
if [ $FULL -eq 1 ]; then
  run f4_m $ENM --time 30 --slot-from 20 --check-from 20
  run f4_m_dp0 $ENM --time 30 --slot-from 20 --check-from 20 --density-projection 0
fi
run f4_mg $ENM --time 20 --slot-from 14 --check-from 14
run f4_mg_brk $ENM --time 20 --slot-from 14 --check-from 14 --break visc_half
for r in $(seq 1 $R); do run f4_p_$r $ENP; done
run f4_p_brk $ENP --break pic
if [ $FULL -eq 1 ]; then
  run f4_p_dp0 $ENP --density-projection 0
  run f4_p_cpu $ENP --backend cpu
  for d in 0.01 0.005; do run f4_p_dt$d $ENP --dt-max $d; done
fi

# F5 Taylor-Green (method and the 3 cm/s production guard are gate row 8r; here production at 2 cm/s)
TG="--scene box --time 5 --fps 10"
if [ $FULL -eq 1 ]; then
  run f5_m $TG --tg 16,0.02 $MET
  for r in $(seq 1 $R); do run f5_p_$r $TG --tg 16,0.02; done
  run f5_p_cpu $TG --tg 16,0.02 --backend cpu
fi

# F6 vortex: Taylor's vortex (R 11.25 mm, 3 cm/s peak) carried 200 mm by 2 cm/s in the empty channel (flat inlet, walls
# without friction, also in the viscosity solve), against the same vortex standing in the closed box.  Method: 10 x
# water (100 x would leave 0.35 % of its energy after 10 s), 5 ms.
VC="--scene channel --plates 0 --inlet 1 --inlet-lps 0.2 --profile flat --start-flow 1 --wall-friction 0 --visc-slip 1 --vortex 100,50,11.25,0.03 --time 10 --fps 10"
VS="--scene box --vortex 64,64,11.25,0.03 --time 10 --fps 10"
VB="${VC/11.25,0.03/11.25,0}"   # the same channel without the vortex: the inlet's background motion in the moving window
run f6_m_c $VC --viscosity-x 10 --dt-max 0.005
run f6_m_cbg $VB --viscosity-x 10 --dt-max 0.005
run f6_m_s $VS --viscosity-x 10 --dt-max 0.005
run f6_m_brk $VS --viscosity-x 10 --dt-max 0.005 --break pic
for r in $(seq 1 $R); do run f6_p_c_$r $VC; run f6_p_s_$r $VS; done
run f6_p_cbg_1 $VB
run f6_p_s_brk $VS --break pic
[ $FULL -eq 1 ] && run f6_p_s_cpu $VS --backend cpu

# F7 rest: the production channel with its plates at rest (gravity on), 3 s
RE="--scene channel --time 3 --fps 10 --rest-check 1 --check-from 0.5"
[ $FULL -eq 1 ] && run f7_m $RE --dt-max 0.005
run f7_p $RE
run f7_brk $RE --break rest_gravity --time 1
[ $FULL -eq 1 ] && run f7_cpu --scene channel --time 1 --fps 10 --rest-check 1 --check-from 0.5 --backend cpu --plates 0 --set TANK=0.1,0.1,0.1

# F8 bookkeeping: the production channel with its plates, 12 s (as gate rows 8g / 8h, which judge it); the wall splitting
# at the plates (SPLIT, SPLIT_MEAN: question 1 of the step 12 report)
if [ $FULL -eq 1 ]; then
  for r in 1 2; do run f8_p_$r --scene channel --inlet 1 --time 12 --fps 10 --flow-from 5 --split-check 1 --check-from 5; done
fi

T1=$(date +%s)
echo "runs done in $((T1 - T0)) s"
python3 tools/smooth_bench_table.py "$OUT" "$MODE"
rc=$?
exit $rc
