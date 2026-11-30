#!/bin/bash
# obstacle_bench.sh: flow around obstacles, where vortices form and shed, each against a published answer, at two
# settings, one results table (plan step 13, 2026-11-25).  Product: the stated accuracy of the simulator's wakes.
#
#   tools/obstacle_bench.sh            the whole benchmark (about 150 minutes on the graphics card alone)
#   tools/obstacle_bench.sh --gate     the rows tools/check_all.sh adds (about 20 minutes): method pass/fail where the
#                                      physics passes, guards where it does not, production guards, each with a
#                                      deliberate error that must fail
#   --out DIR  (default: a new /tmp/water3d-obstacle.XXXXXX)
#   --method-cell-mm H --method-dt S --prod-cell-mm H --prod-dt S   cell size and step cap of the two settings (plan step 14
#                                      reruns the benchmark at several of them); defaults 1 mm / 5 ms and 2 mm / 20 ms
#
# Settings.  METHOD: the viscosity chosen for the exact Reynolds number (Re = Ubar D / nu, Ubar = 2 cm/s, D = 20 mm),
# 1 mm cells (D = 20 cells), 5 ms step cap: is the physics implemented correctly?  PRODUCTION: water (1e-6 m^2/s), 2 mm
# cells, 20 ms step cap, 2 cm/s, APIC: what the dataset uses; its rows are regression guards (measured + spread).
#
# Cases (Water3DRun's OBSTACLE / OBSTACLE_PERIODIC / WAKE lines; tools/water3d_obstacle.h):
#   C0 meter  the force meter on known answers: water at rest around the channel's cylinder (buoyancy g pi R^2, exact);
#             the 2D-1 drag by the surface integral and by the control-volume momentum balance at 1 mm and 0.5 mm
#   C1 2D-1   Schaefer & Turek 1996, Re 20, steady: cD, cL, La / D, dp / Ubar^2 (Table 3)
#   C2 2D-2   Schaefer & Turek 1996, Re 100, periodic: St, cD max, cL max, dp half a period after the lift's maximum (Table 4)
#   C3 onset  the Reynolds number where shedding starts (Re_c ~ 48 for this geometry, Cach et al. 2025, Colombo et al.
#             2025): the growth rate of the lift's oscillation at several Re, fitted linear in Re; Re_c,measured / 48.5 is
#             the solver's effective viscosity in a wake
#   C4 plate  a flat plate at 45 deg in the same channel: St on the projected width against Fage & Johansen 1927 (0.148),
#             Chen & Fang 1996 (0.16) and 2D simulations (0.13-0.17): looser (unconfined plates, ours 17 % blockage)
#   C5 plates the dataset channel with its three plates (production): the plates' shedding frequency and its run-to-run
#             spread (no published answer: a regression guard), ink pictures
# Backward-facing step (Armaly et al. 1983): dropped, no reference value that could be verified (see the report).
# Limits: reports/step13-obstacle-benchmarks-2026-11-25.md (written down before the results).
set -u
cd "$(dirname "$0")/.." || exit 2
W=build/Water3DRun
MODE=full; OUT=""
MC=1; MDT=0.005; PC=2; PDT=0.02
while [ $# -gt 0 ]; do
  case "$1" in
    --gate) MODE=gate ;;
    --out) OUT="$2"; shift ;;
    --method-cell-mm) MC="$2"; shift ;;
    --method-dt) MDT="$2"; shift ;;
    --prod-cell-mm) PC="$2"; shift ;;
    --prod-dt) PDT="$2"; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
[ -n "$OUT" ] || OUT=$(mktemp -d /tmp/water3d-obstacle.XXXXXX)
mkdir -p "$OUT"
T0=$(date +%s)
run() { local tag=$1; shift; $W "$@" --state 0 --pictures 0 --quiet 1 --out "$OUT/$tag" > "$OUT/$tag.log" 2>&1; }
R=3; [ "$MODE" = gate ] && R=1      # card runs of a case (run-to-run spread)
FULL=0; [ "$MODE" = full ] && FULL=1
echo "obstacle benchmark ($MODE), $(date '+%F %T'), method ${MC} mm / ${MDT} s, production ${PC} mm / ${PDT} s, logs in $OUT"
echo "settings method_cell_mm=$MC method_dt=$MDT prod_cell_mm=$PC prod_dt=$PDT" > "$OUT/settings.txt"

MET="--set CELL_MM=$MC --dt-max $MDT"
PRO="--set CELL_MM=$PC --dt-max $PDT"
CY="--scene cylinder --cyl-d-mm 20"

# C0 the meter: buoyancy at rest (the channel's 20 mm cylinder, full, gravity on, closed), deliberate error rest_gravity
RE="--scene channel --plates 0 --obstacle cylinder --obstacle-force 1 --time 1 --fps 10 --force-from 0.3"
run c0_rest $RE
run c0_rest_brk $RE --break rest_gravity

# The physics (method) rows are judged with the density projection off (OFF=--density-projection 0; a numerical device:
# at a body it relaxes pile-ups and moves the drag by 3-4 %, step 13), as step 12 judged its duct; the solver as is runs
# too (INFO and a guard).
OFF="--density-projection 0"
HALF="--set CELL_MM=$(awk -v c="$MC" 'BEGIN{print c / 2}') --dt-max $(awk -v d="$MDT" 'BEGIN{print d / 2}')"
# C1 2D-1 (Re 20, steady; 30 s, window 20-30 s = 10 D / Ubar)
for r in $(seq 1 $R); do run c1_mo_$r $CY --re 20 $MET $OFF --time 30 --fps 5 --force-from 20; done
run c1_mo_brk $CY --re 20 $MET $OFF --time 30 --fps 5 --force-from 20 --break visc_half
for r in $(seq 1 $R); do run c1_m_$r $CY --re 20 $MET --time 30 --fps 5 --force-from 20; done
run c1_p_re20 $CY --re 20 $PRO --time 30 --fps 5 --force-from 20
if [ $FULL -eq 1 ]; then
  run c1_mo_half $CY --re 20 $HALF $OFF --time 25 --fps 5 --force-from 18
  run c1_p_cpu $CY --re 20 $PRO --time 30 --fps 5 --force-from 20 --backend cpu
  run c1_p_gpu $CY --re 20 $PRO --time 30 --fps 5 --force-from 20
fi

# C2 2D-2 (Re 100, periodic; 60 s, window 35-60 s, about 7 cycles)
for r in $(seq 1 $R); do run c2_mo_$r $CY --re 100 $MET $OFF --time 60 --fps 20 --force-from 35; done
run c2_mo_brk $CY --re 100 $MET $OFF --time 40 --fps 20 --force-from 25 --break pic
for r in $(seq 1 $R); do run c2_m_$r $CY --re 100 $MET --time 60 --fps 20 --force-from 35; done
run c2_p_re100 $CY --re 100 $PRO --time 60 --fps 10 --force-from 30
[ $FULL -eq 1 ] && run c2_mo_half $CY --re 100 $HALF $OFF --time 50 --fps 20 --force-from 30

# production cylinder: water, Re 400 at D = 20 mm and 2 cm/s
for r in $(seq 1 $R); do run cP_$r $CY $PRO --time 60 --fps 10 --force-from 30; done
run cP_brk $CY $PRO --time 60 --fps 10 --force-from 30 --break pic

# C3 onset of shedding: the saturated oscillation of the v probe at Re 50 / 55 / 60 / 70 / 80 (amplitude^2 linear in Re -
# Re_c), and the St(Re) curve 150 / 200 / 300 / 400 for the production wake's effective Re
if [ $FULL -eq 1 ]; then
  for re in 50 55 60 70 80; do run c3_re$re $CY --re $re $MET --time 80 --fps 10 --force-from 50; done
  for re in 150 200 300 400; do run c3_re$re $CY --re $re $MET --time 60 --fps 20 --force-from 35; done
fi

# C4 inclined plate (60 deg like the dataset's plates, chord 26 mm, 4 mm thick: the dataset's thickness ratio 8 / 52; Re 200 on
# the chord; method only)
PL="--scene plate --cyl-d-mm 26 --plate-angle 60 --plate-thick-mm 4"
if [ $FULL -eq 1 ]; then
  run c4_m $PL --re 200 $MET --time 60 --fps 20 --force-from 30
  run c4_m_h8 $PL --re 200 $MET --time 60 --fps 20 --force-from 30 --cyl-h-d 8.2   # half the blockage (the confinement test)
  # no production plate: a 2-cell plate in the stream at 2 mm / 20 ms blows up at the first step (also with the solver
  # before step 13; it survives at 5 ms): a defect found by step 13, see the report
fi

# C5 the dataset channel with its three plates (production): the plates' wakes over 10-30 s, 3 runs; one with ink pictures
CH="--scene channel --inlet 1 --time 30 --fps 10 --wake-from 10"
for r in $(seq 1 $R); do run c5_p_$r $CH; done
run c5_p_brk $CH --break pic
if [ $FULL -eq 1 ]; then
  $W $CH --ink 1 --pictures 1 --fps 2 --state 0 --quiet 1 --out "$OUT/c5_ink" > "$OUT/c5_ink.log" 2>&1
fi

T1=$(date +%s)
echo "runs done in $((T1 - T0)) s"
python3 tools/obstacle_bench_table.py "$OUT" "$MODE"
exit $?
