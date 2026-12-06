#!/bin/bash
# check_all.sh: one command that runs every check of the 3D water solver and the viewer
# and prints PASS / FAIL per check.  Run it before and after every change (plan rows 5+):
# a check that passed before and fails after is a regression of that change.
#
#   tools/check_all.sh                  about 100 minutes, needs the graphics card (51 min on 2026-11-24 before step 11's rows,
#                                       54 min after them; step 12's smooth-flow rows add about 12 min, step 13's inlet and
#                                       obstacle rows about 20 min, step 15's ground-truth rows about 7 min, the rig's rows of
#                                       2026-11-29 about 3 min)
#   tools/check_all.sh --full           adds the CPU nozzle tests, the CPU thin-layer test, the CPU solid tests with a CPU/GPU
#                                       comparison, the 0.1 m quick scorecard and the full scorecard
#                                       (about 20 minutes more; run it alone on the card)
#   tools/check_all.sh --update-baseline   rewrite tools/check_baseline.txt (only after a change that is
#                                       MEANT to alter the CPU results; say so in the commit)
#   --no-viewer   skip the two checks that open a viewer window     --keep   keep the logs
#
# What a FAIL means: see the log named in the row (folder printed at the end).
# Known and accepted: the quick scorecard passes 28 of 35 (27 to 29 with graphics-card noise); the rows
# that fail belong to later plan rows (wave energy loss, bubble).  The CPU rows must repeat to every digit.
set -u
cd "$(dirname "$0")/.." || exit 2
# 2026-12-05: every call of a tool runs under a time limit (W3D_ROW_LIMIT seconds, default 3600).  Gate 4 of 2026-12-04
# stood for two and a half hours in the solid test (a test loop that never ended after the solver had stopped); a tool
# that hangs now ends its row as a FAIL and the gate goes on.  B and W are shell functions: "$B args" works as before.
ROW_LIMIT=${W3D_ROW_LIMIT:-3600}
w3d_limited() {
  local tool=$1; shift
  timeout -k 30 "$ROW_LIMIT" "$tool" "$@"; local rc=$?
  if [ $rc -eq 124 ] || [ $rc -eq 137 ]; then echo "ROW_TIMEOUT $tool $* (stopped after $ROW_LIMIT s)"; fi
  return $rc
}
w3d_bench() { w3d_limited build/Water3DBenchmark "$@"; }
w3d_run() { w3d_limited build/Water3DRun "$@"; }
B=w3d_bench
C=build/Water3DBackendCompare
BASE=tools/check_baseline.txt
FULL=0; UPDATE=0; VIEWER=1; KEEP=0
for a in "$@"; do
  case "$a" in
    --full) FULL=1 ;;
    --update-baseline) UPDATE=1 ;;
    --no-viewer) VIEWER=0 ;;
    --keep) KEEP=1 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done
OUT=$(mktemp -d /tmp/water3d-check.XXXXXX)
FAILS=0; SKIPS=0
row() { printf "%-40s %-5s %s\n" "$1" "$2" "$3"; [ "$2" = FAIL ] && FAILS=$((FAILS + 1)); [ "$2" = SKIP ] && SKIPS=$((SKIPS + 1)); return 0; }
num() { grep -o -E "$1=[0-9.eE+-]+" "$2" | tail -1 | cut -d= -f2; }

echo "3D water checks, $(date '+%F %T'), logs in $OUT"
echo

# 1. build
cmake --build build -j20 > "$OUT/build.log" 2>&1; rc=$?
w=$(grep -c -i "warning:" "$OUT/build.log")
if [ $rc -eq 0 ] && [ "$w" -eq 0 ]; then row "build" PASS "up to date, 0 warnings"; else row "build" FAIL "rc=$rc warnings=$w (build.log)"; fi

# 2. the benchmark's own probes
$B --self-test > "$OUT/selftest.log" 2>&1
l=$(grep -E "^self_test" "$OUT/selftest.log" | tail -1)
if echo "$l" | grep -q "failed=0"; then row "benchmark self-test" PASS "$l"; else row "benchmark self-test" FAIL "${l:-no result} (selftest.log)"; fi

# 3. units
$B --units-test > "$OUT/units.log" 2>&1
l=$(grep -E "^units_test" "$OUT/units.log" | tail -1)
if echo "$l" | grep -q " failed=0 "; then row "units test (graphics card)" PASS "$l"; else row "units test (graphics card)" FAIL "${l:-no result} (units.log)"; fi

# 4. nozzle emitter
$B --emitter-test > "$OUT/emitter_gpu.log" 2>&1
l=$(grep -E "^emitter_test" "$OUT/emitter_gpu.log" | tail -1)
if echo "$l" | grep -q " failed=0 "; then row "nozzle tests (graphics card)" PASS "$l"; else row "nozzle tests (graphics card)" FAIL "${l:-no result} (emitter_gpu.log)"; fi

# 5. quick scorecard
$B --quick > "$OUT/quick.log" 2>&1
l=$(grep -E "^rows=" "$OUT/quick.log" | tail -1)
p=$(echo "$l" | grep -o -E "pass=[0-9]+" | cut -d= -f2)
if [ -n "${p:-}" ] && [ "$p" -ge 27 ]; then row "quick scorecard" PASS "$l (expected 28, noise 27-29)"; else row "quick scorecard" FAIL "${l:-no result} (quick.log)"; fi

# 6. CPU rows, digit for digit
$B --backend cpu --only 52x24x8 > "$OUT/cpu_rows.log" 2>&1
grep "^BENCH " "$OUT/cpu_rows.log" | sed -E 's/ reference=.*//' > "$OUT/cpu_rows.txt"
n=$(wc -l < "$OUT/cpu_rows.txt")
if [ "$UPDATE" -eq 1 ]; then
  cp "$OUT/cpu_rows.txt" "$BASE"; row "CPU rows against the baseline" PASS "baseline rewritten ($n rows)"
elif [ ! -f "$BASE" ]; then
  row "CPU rows against the baseline" SKIP "no $BASE (run with --update-baseline once)"
elif [ "$n" -gt 0 ] && diff -q "$BASE" "$OUT/cpu_rows.txt" > /dev/null; then
  row "CPU rows against the baseline" PASS "$n rows identical to every digit"
else
  d=$(diff "$BASE" "$OUT/cpu_rows.txt" | grep -c "^>")
  row "CPU rows against the baseline" FAIL "$d of $n rows differ (diff $BASE $OUT/cpu_rows.txt)"
fi

# 6b. SDF solids (plan row 5): geometry, glass at rest (single and two-phase), glass filled by a nozzle,
#     a closed glass shaken (nothing through a wall), flux through a pipe, tilted box at rest, film on an
#     incline at three box sizes, OBJ export, nozzle inflow; and S11-S16 in the viewer's own tank (2026-11-19):
#     wall crossings at 0.5-4 cells per step, the brush behind a wall, the particle count of an overflowing
#     glass, two bodies of water that do not touch, rest in the glass after a pour, pipe / box / sphere
$B --solid-test > "$OUT/solid_gpu.log" 2>&1
l=$(grep -E "^solid_test" "$OUT/solid_gpu.log" | tail -1)
if echo "$l" | grep -q " failed=0 "; then row "solid tests (graphics card)" PASS "$l"; else row "solid tests (graphics card)" FAIL "${l:-no result} (solid_gpu.log)"; fi

# 6b'. the wall leak tests: a closed glass shaken at 0.9 and 2 cells per step keeps every particle (S10, 2 mm cells), and the
#      viewer's glass, half full and thrown, lets none through at 0.5, 1, 2, 4 cells per step and with a 5.8-cell first step
#      (S11); the test catches the push of before 2026-11-19 (along the gradient only).  Since the zero-pressure holes at
#      walls are gone that push no longer leaks at 2 cells per step or less (S10 reads 0 with it): S11 at 4 cells and at the
#      first step is where it fails.
sl=$(grep -E "^  S1[01]_(sealed_glass_leaked|wall_crossings)" "$OUT/solid_gpu.log" | awk '{printf "%d ", $2}')
sf=$(grep -E "^  S1[01]_(sealed_glass_leaked|wall_crossings)" "$OUT/solid_gpu.log" | grep -c FAIL)
sn=$(grep -c -E "^  S1[01]_(sealed_glass_leaked|wall_crossings)" "$OUT/solid_gpu.log")
$B --solid-test --only cross --solid-break no_path > "$OUT/solid_cross_break.log" 2>&1
bl=$(grep -E "^  S11_wall_crossings" "$OUT/solid_cross_break.log" | awk '{printf "%d ", $2}')
if [ "$sn" = "7" ] && [ "$sf" = "0" ] && grep -q " failed=[1-9]" "$OUT/solid_cross_break.log"; then
  row "glass wall leak (thrown and shaken)" PASS "particles through a wall: ${sl}; the old push lets through ${bl}(0.5 1 2 4 cells per step, first step at the cap)"
else
  row "glass wall leak (thrown and shaken)" FAIL "particles through: ${sl:-?}, old push ${bl:-?} (solid_gpu.log, solid_cross_break.log)"
fi

# 6b''. the audit rows of 2026-11-19 (S12-S15: the viewer's tank, presets, nozzle and brush, every particle followed by an
#       id) catch the errors they were written for: the brush filling cells behind a wall, one particle lost, and empty
#       cells under water counted as air (zero-pressure holes); and the display rows (S17: the water falling off an object is
#       drawn, by the surface or as drops) catch the viewer drawing the surface alone; and the two-phase rows of the same
#       day (S18: cut cells under the water of a glass that are air in name only, the film outside an overflowing glass
#       bumped through its wall; S19: the viewer's divergence field in cut cells) catch the code of before
ab=""; af=0
for pair in "brush:brush_through" "count:lose_particle" "bodies:lose_particle" "calm:no_extend" "display:no_drops" \
            "twophase_holes:no_extend" "twophase_wall:bump_through" "divfield:plain_divergence"; do
  only=${pair%%:*}; brk=${pair##*:}
  $B --solid-test --only "$only" --solid-break "$brk" > "$OUT/solid_break_${only}.log" 2>&1
  f=$(grep -E "^solid_test" "$OUT/solid_break_${only}.log" | grep -o -E "failed=[0-9]+" | cut -d= -f2)
  ab="$ab$only/$brk ${f:-?} "
  [ -n "${f:-}" ] && [ "$f" -ge 1 ] || af=1
done
if [ "$af" -eq 0 ]; then row "solid audit rows catch their errors" PASS "rows failed with each deliberate error: $ab"; else row "solid audit rows catch their errors" FAIL "rows failed: $ab (solid_break_*.log; each must be at least 1)"; fi

# 6c. the three solid scenes of the compare tool run and keep their liquid where it belongs
$C --scene glass --backend gpu --tank 0.1,0.1,0.1 --cell-mm 2 --sim-time 0.6 --emitter-diameter-mm 8 --emitter-flow-lps 0.03 \
   --emitter-stop 0.4 > "$OUT/scene_glass.log" 2>&1
gi=$(num inside_over_delivered "$OUT/scene_glass.log")
$C --scene pipe --backend gpu --tank 0.16,0.08,0.08 --cell-mm 2 --open-top 1 --sim-time 0.8 --emitter-speed 0.3 > "$OUT/scene_pipe.log" 2>&1
pq=$(num flux_over_q "$OUT/scene_pipe.log")
$C --scene obstacle --backend gpu --tank 0.1,0.1,0.1 --cell-mm 2 --sim-time 0.4 --emitter-flow-lps 0.05 --emitter-diameter-mm 10 > "$OUT/scene_obstacle.log" 2>&1
oi=$(num particles_inside_sphere "$OUT/scene_obstacle.log")
if [ -n "${gi:-}" ] && [ -n "${pq:-}" ] && [ "${oi:-1}" = "0" ] && awk -v g="$gi" -v q="$pq" 'BEGIN{exit !(g > 0.998 && q > 0.93 && q < 1.07)}'; then
  row "glass, pipe and obstacle scenes" PASS "glass holds $gi of the delivered, pipe grid flux $pq Q, 0 particles in the sphere"
else
  row "glass, pipe and obstacle scenes" FAIL "glass ${gi:-?}, pipe ${pq:-?} Q, sphere ${oi:-?} (scene_*.log)"
fi

# 6d. thin layers on the floor (2026-11-19): flat layers at rest stay at rest and are drawn, the solver residual
#     during a pour, first standing waves, a film spread from a disc, a poured 4 mm layer settles (the known
#     failures belong to plan rows 17 and 28)
$B --thin-test > "$OUT/thin_gpu.log" 2>&1
l=$(grep -E "^thin_test" "$OUT/thin_gpu.log" | tail -1)
if echo "$l" | grep -q " failed=0 "; then row "thin layers (graphics card)" PASS "$l"; else row "thin layers (graphics card)" FAIL "${l:-no result} (thin_gpu.log)"; fi

# 7. the target experiment: a tap in a 10 cm tank delivers flow rate x time
$C --scene tap --backend gpu --tank 0.1,0.1,0.1 --cell-mm 2 --sim-time 0.3 --pool-height 0.2 \
   --emitter-diameter-mm 8 --emitter-flow-lps 0.05 > "$OUT/tap.log" 2>&1
r=$(num delivered_over_requested "$OUT/tap.log"); d=$(num delivered_l "$OUT/tap.log"); q=$(num requested_l "$OUT/tap.log")
if [ -n "${r:-}" ] && awk -v r="$r" 'BEGIN{exit !(r > 0.999 && r < 1.001)}' && grep -q "status=ok" "$OUT/tap.log"; then
  row "tap pour, 10 cm tank, 2 mm cells" PASS "delivered $d of $q L"
else
  row "tap pour, 10 cm tank, 2 mm cells" FAIL "delivered ${d:-?} of ${q:-?} L (tap.log)"
fi

# 8. a nozzle the grid cannot represent is refused in the open
$C --scene tap --backend gpu --nx 64 --ny 64 --nz 48 --pool-height 0.3 --sim-time 0.1 \
   --emitter-diameter-mm 5 --emitter-flow-lps 2 > "$OUT/too_small.log" 2>&1
d=$(num delivered_l "$OUT/too_small.log"); ms=$(grep -o -E " max_speed=[0-9.]+" "$OUT/too_small.log" | tail -1 | cut -d= -f2)
if grep -q "status=too_small" "$OUT/too_small.log" && awk -v d="${d:-1}" -v m="${ms:-99}" 'BEGIN{exit !(d == 0 && m < 1)}'; then
  row "too small nozzle is refused" PASS "status too_small, nothing emitted, pool at rest"
else
  row "too small nozzle is refused" FAIL "delivered ${d:-?} L, max speed ${ms:-?} m/s (too_small.log)"
fi

# 8b-8e. the command-line run with no window (plan step 7, build/Water3DRun, 2026-11-22): the workspace as set up, the
#     viewer's own set-up code (src/water3d_setup.cpp), frames at exact simulated times, particle state files.
#     Every row is also run with a deliberate error (--break) that must make it fail.
W=w3d_run   # build/Water3DRun under the time limit (w3d_limited, at the top)
# 8b. frame k is taken at exactly k / fps s of simulated time.  Limit 5e-9 s: four half-units of the float rounding
#     of a 20 ms step (the solver's step is a float); at 30 fps, at 1000 fps (every frame shorter than one step) and
#     at 7 fps (many steps a frame).  frame_late (the frame at the first step past its time) must fail.
fa=""; fb=0
for spec in "1:30" "0.1:1000" "1:7"; do
  t=${spec%%:*}; f=${spec##*:}
  $W --scene tap10 --time "$t" --fps "$f" --state 0 --pictures 0 --quiet 1 --out "$OUT/run_ft_$f" > "$OUT/run_ft_$f.log" 2>&1
  e=$(num max_time_error_s "$OUT/run_ft_$f.log"); n=$(num frames "$OUT/run_ft_$f.log")
  want=$(awk -v t="$t" -v f="$f" 'BEGIN{printf "%d", t * f + 1.5}')
  fa="$fa${f}fps ${e:-?} s, "
  awk -v e="${e:-1}" -v n="${n:-0}" -v w="$want" 'BEGIN{exit !(e <= 5e-9 && n == w)}' || fb=1
done
$W --scene tap10 --time 0.3 --fps 30 --state 0 --pictures 0 --quiet 1 --break frame_late --out "$OUT/run_ft_break" > "$OUT/run_ft_break.log" 2>&1
eb=$(num max_time_error_s "$OUT/run_ft_break.log")
if [ "$fb" -eq 0 ] && awk -v e="${eb:-0}" 'BEGIN{exit !(e > 5e-9)}'; then
  row "run: frame times exact" PASS "largest error ${fa}limit 5e-9 s; frame_late gives ${eb} s"
else
  row "run: frame times exact" FAIL "largest error ${fa}frame_late ${eb:-?} s (run_ft_*.log)"
fi

# 8c. every state file written is read back and equals the particles (header and every float, bit for bit); the
#     reader's count equals the frame record's.  state_io (the writer stores v where w belongs) must fail.
$W --scene tap10 --time 0.3 --fps 30 --verify-state 1 --pictures 0 --quiet 1 --out "$OUT/run_state" > "$OUT/run_state.log" 2>&1
sf=$(num state_files "$OUT/run_state.log"); sx=$(num state_failed "$OUT/run_state.log"); bpf=$(num state_bytes_per_frame "$OUT/run_state.log")
lastf=$(ls "$OUT/run_state/state" 2>/dev/null | tail -1)
cnt=$($W --read "$OUT/run_state/state/$lastf" 2>/dev/null | grep -o -E "count=[0-9]+" | cut -d= -f2)
nl=$(grep -v "^#" "$OUT/run_state/frames.txt" 2>/dev/null | tail -1 | awk '{print $19}')
$W --scene tap10 --time 0.3 --fps 30 --verify-state 1 --pictures 0 --quiet 1 --break state_io --out "$OUT/run_state_break" > "$OUT/run_state_break.log" 2>&1
sxb=$(num state_failed "$OUT/run_state_break.log")
if [ "${sf:-0}" = "10" ] && [ "${sx:-1}" = "0" ] && [ -n "${cnt:-}" ] && [ "$cnt" = "${nl:-x}" ] && [ "${sxb:-0}" -ge 1 ]; then
  row "run: state files read back" PASS "10 of 10 identical, last $cnt particles, mean $bpf bytes per frame (128 + 32 per particle); state_io: $sxb fail"
else
  row "run: state files read back" FAIL "files ${sf:-?}, failed ${sx:-?}, count ${cnt:-?} vs ${nl:-?}, state_io failed ${sxb:-?} (run_state*.log)"
fi

# 8d. 30 and 60 frames per second give the same state at the same simulated time (0.33, 0.67 and 1 s) within the
#     run-to-run spread of the graphics card, measured here with three runs of each: delivered volume and particle
#     count exactly, rms speed, kinetic energy and centre height within 3 x the larger range of the two sets (at least
#     0.3 % of the value: about 4 sd of 8 runs measured on 2026-11-22).  Shortening the step before a frame is a
#     numerical device; on the CPU (bit-repeatable) 60 against 30 fps moved rms speed -0.5 / +0.1 % and kinetic
#     energy -1.0 / +0.2 % at 0.67 / 1 s.  frame_emitter (the nozzle rebuilt at every frame) must fail.
for i in 1 2 3; do
  $W --scene tap10 --time 1 --fps 30 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_f30_$i" > "$OUT/run_f30_$i.log" 2>&1
  $W --scene tap10 --time 1 --fps 60 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_f60_$i" > "$OUT/run_f60_$i.log" 2>&1
done
$W --scene tap10 --time 1 --fps 60 --state 0 --pictures 0 --quiet 1 --break frame_emitter --out "$OUT/run_f60_break" > "$OUT/run_f60_break.log" 2>&1
fps_cmp() {   # $1 = the 60 fps runs' folders (glob); prints the worst ratio difference / allowed and "BAD" when over
  awk -v sixty="$1" '
    FNR == 1 { file = FILENAME; is60 = (index(file, sixty) > 0) }
    /^#/ { next }
    { fr = $1 + 0; step = is60 ? 2 : 1; if (fr % (10 * step) != 0 || fr == 0) next; k = fr / step;
      set = is60 ? "b" : "a"; n[set, k]++;
      split("11 19 21 26 24", c, " ");
      for (q = 1; q <= 5; q++) { v = $(c[q]) + 0; s[set, k, q] += v; if (n[set, k] == 1 || v < lo[set, k, q]) lo[set, k, q] = v; if (n[set, k] == 1 || v > hi[set, k, q]) hi[set, k, q] = v } }
    END { worst = 0; bad = 0; split("delivered particles rms kinetic height", nm, " ");
      for (k = 10; k <= 30; k += 10) for (q = 1; q <= 5; q++) {
        if (n["a", k] == 0 || n["b", k] == 0) { bad = 1; continue }
        ma = s["a", k, q] / n["a", k]; mb = s["b", k, q] / n["b", k]; d = ma - mb; if (d < 0) d = -d;
        if (q <= 2) { if (d != 0) bad = 1; continue }
        r = hi["a", k, q] - lo["a", k, q]; r2 = hi["b", k, q] - lo["b", k, q]; if (r2 > r) r = r2;
        allow = 3 * r; fl = 0.003 * (ma < 0 ? -ma : ma); if (allow < fl) allow = fl;
        if (d / allow > worst) { worst = d / allow; wn = nm[q] " at " k / 30 " s" }
        if (d > allow) bad = 1 }
      printf "worst %s: difference %.2f of allowed%s", wn, worst, bad ? " BAD" : "" }' "$OUT"/run_f30_[123]/frames.txt $2
}
fc=$(fps_cmp run_f60_ "$OUT/run_f60_1/frames.txt $OUT/run_f60_2/frames.txt $OUT/run_f60_3/frames.txt")
fcb=$(fps_cmp run_f60_break "$OUT/run_f60_break/frames.txt")
if echo "$fc" | grep -q -v BAD && echo "$fcb" | grep -q BAD; then
  row "run: 30 and 60 fps agree" PASS "delivered and particles equal; $fc; frame_emitter: BAD"
else
  row "run: 30 and 60 fps agree" FAIL "$fc; frame_emitter: ${fcb:-?} (run_f30_*, run_f60_*)"
fi

# 8e. the channel of step 6 (500 x 100 x 100 mm since 2026-11-24, 300 mm before; 2 mm cells, three slanted full-depth
#     plates 4 cells thick at 135 / 215 / 235 mm), closed and
#     completely full of water, at rest for 3 s: rms speed under 0.1 mm/s and no particle faster than 1 mm/s (physics
#     says 0; 10 s measured 2026-11-22: rms 4 um/s, fastest 0.12 mm/s), no particle inside a plate (deeper than 0.1
#     cell), none through a plate (every particle followed), particle count constant.  no_extend (empty cut cells as
#     zero-pressure holes) must fail it.  INFO, not judged: 1 s with an eddy of 5.5 cm/s (particles that sit within
#     0.3 cell of the square plate tips, outside the plate as the solver's grid SDF sees it: a resolution limit, step 14)
$W --scene channel --time 3 --fps 30 --track 1 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_ch_rest" > "$OUT/run_ch_rest.log" 2>&1
cl=$(grep "^CHANNEL" "$OUT/run_ch_rest.log" | tail -1)
crms=$(echo "$cl" | grep -o -E "max_rms_m_s=[0-9.eE+-]+" | cut -d= -f2); cmax=$(echo "$cl" | grep -o -E "max_speed_m_s=[0-9.eE+-]+" | cut -d= -f2)
cin=$(echo "$cl" | grep -o -E "max_in_plates=[0-9]+" | cut -d= -f2); ccr=$(echo "$cl" | grep -o -E "crossings=[0-9]+" | cut -d= -f2)
cn0=$(echo "$cl" | grep -o -E "particles_first=[0-9]+" | cut -d= -f2); cmm=$(echo "$cl" | grep -o -E "particles_last_min_max=[0-9]+,[0-9]+" | cut -d= -f2)
$W --scene channel --time 0.3 --fps 30 --track 1 --state 0 --pictures 0 --quiet 1 --break no_extend --out "$OUT/run_ch_break" > "$OUT/run_ch_break.log" 2>&1
clb=$(grep "^CHANNEL" "$OUT/run_ch_break.log" | tail -1)
brms=$(echo "$clb" | grep -o -E "max_rms_m_s=[0-9.eE+-]+" | cut -d= -f2); bin=$(echo "$clb" | grep -o -E "max_in_plates=[0-9]+" | cut -d= -f2)
$W --scene channel --time 1 --fps 30 --track 1 --push-speed 0.055 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_ch_push" > "$OUT/run_ch_push.log" 2>&1
clp=$(grep "^CHANNEL" "$OUT/run_ch_push.log" | tail -1)
pin=$(echo "$clp" | grep -o -E "max_in_plates=[0-9]+" | cut -d= -f2); pcr=$(echo "$clp" | grep -o -E "crossings=[0-9]+" | cut -d= -f2)
pmax=$(echo "$clp" | grep -o -E "max_speed_m_s=[0-9.eE+-]+" | cut -d= -f2)
if [ -n "${crms:-}" ] && awk -v r="$crms" -v m="${cmax:-1}" 'BEGIN{exit !(r < 1e-4 && m < 1e-3)}' && [ "${cin:-1}" = "0" ] && [ "${ccr:-1}" = "0" ] \
   && [ "$cmm" = "$cn0,$cn0" ] && awk -v r="${brms:-0}" -v i="${bin:-0}" 'BEGIN{exit !(r >= 1e-4 || i > 0)}'; then
  row "run: channel full of water at rest" PASS "rms $crms m/s, fastest $cmax m/s, 0 in / 0 through a plate, $cn0 particles kept; no_extend: rms $brms, $bin in a plate; INFO eddy 5.5 cm/s: ${pin:-?} at plate tips, ${pcr:-?} through, fastest ${pmax:-?} m/s"
else
  row "run: channel full of water at rest" FAIL "rms ${crms:-?}, fastest ${cmax:-?}, in ${cin:-?}, through ${ccr:-?}, particles ${cn0:-?} -> ${cmm:-?}; no_extend rms ${brms:-?} in ${bin:-?} (run_ch_*.log)"
fi

# 8f. the channel full of water once it moves (step 7's open defect, cause found 2026-11-23): an eddy of 5.5 cm/s for
#     2 s, with and without the plates.  No particle faster than 3 x the eddy's speed (physics: the eddy's own peak,
#     about 1.8 x where a plate leaves 55 % of the height, more at a tip; measured 2026-11-23: 1.7 x with the plates,
#     1.0 x without).  The cause was a gap in the particles (a strained 2 x 2 x 2 lattice opens slabs through the depth)
#     counted as air, p = 0 inside the full box, with 1000 Pa of hydrostatic pressure around it; a full box now has no
#     air cell (Params::liquidFillsBox).  air_holes (the old rule) must fail it (gaps at about 1.4 s, 0.6 m/s).
$W --scene channel --time 2 --fps 10 --push-speed 0.055 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_push_p" > "$OUT/run_push_p.log" 2>&1
$W --scene channel --time 2 --fps 10 --push-speed 0.055 --plates 0 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_push_e" > "$OUT/run_push_e.log" 2>&1
$W --scene channel --time 2 --fps 10 --push-speed 0.055 --plates 0 --break air_holes --state 0 --pictures 0 --quiet 1 --out "$OUT/run_push_b" > "$OUT/run_push_b.log" 2>&1
mp=$(num max_speed_m_s "$OUT/run_push_p.log"); me=$(num max_speed_m_s "$OUT/run_push_e.log"); mb=$(num max_speed_m_s "$OUT/run_push_b.log")
if awk -v a="${mp:-9}" -v b="${me:-9}" -v c="${mb:-0}" 'BEGIN{exit !(a <= 0.165 && b <= 0.165 && c > 0.165)}'; then
  row "run: moving full channel, no fast water" PASS "fastest $mp m/s with the plates, $me without (limit 0.165 = 3 x 0.055); air_holes: $mb m/s"
else
  row "run: moving full channel, no fast water" FAIL "fastest ${mp:-?} with the plates, ${me:-?} without, air_holes ${mb:-?} m/s (run_push_*.log)"
fi

# 8g-8k. channel flow (plan step 8, 2026-11-23): the inlet is the whole left face (the step-4 nozzle as large as the
#     face: laminar duct profile, the channel's rate (0.2 L/s since 2026-11-24, step 10; 0.3 before), ramp 1 s), the
#     outlet the whole right face (p = 0, a face that would draw water in is shut), walls that hold the water, gravity
#     folded into the pressure.  Three plates, 12 s, the flow window from 5 s: in the 500 mm channel the particles keep
#     thinning at the walls for several seconds after the ramp (the cell layer at a wall ends 10-15 % short, a sampling
#     effect) and a fixed loss per second weighs more at a lower rate (at 0.3 L/s: 2-4 s out / in 1.0087, 3-8 s 1.0034;
#     at 0.2 L/s: 3-8 s 1.0052, 4-10 s 1.0045, 5-12 s 1.0029).
$W --scene channel --inlet 1 --time 12 --fps 10 --flow-from 5 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_flow" > "$OUT/run_flow.log" 2>&1
# 8g. (a) delivered volume = the set rate x (t - ramp / 2) to one particle (1e-6 L; bookkeeping), the grid's inflow
#     through the face = the set rate to 1e-5 (the faces are scaled to it).  inlet_rate (+10 %) must fail it.
$W --scene channel --inlet 1 --time 2 --fps 10 --break inlet_rate --state 0 --pictures 0 --quiet 1 --out "$OUT/run_flow_rate" > "$OUT/run_flow_rate.log" 2>&1
fd=$(num delivered_L "$OUT/run_flow.log"); fa=$(num analytic_L "$OUT/run_flow.log"); fg=$(num grid_inflow_over_set "$OUT/run_flow.log")
ff=$(num face_flux_over_set "$OUT/run_flow.log"); fr=$(num delivered_over_analytic "$OUT/run_flow_rate.log")
if grep -q "^FLOW .*status=ok" "$OUT/run_flow.log" && awk -v d="${fd:-0}" -v a="${fa:-1}" -v g="${fg:-0}" -v f="${ff:-0}" -v r="${fr:-1}" \
   'function ab(x) { return x < 0 ? -x : x } BEGIN{exit !(ab(d - a) <= 1e-6 && ab(g - 1) <= 1e-5 && ab(f - 1) <= 1e-5 && ab(r - 1) > 0.01)}'; then
  row "run: inlet delivers the set rate" PASS "delivered $fd L, set rate x (t - ramp/2) $fa L, grid inflow / set $fg; inlet_rate: delivered / set $fr"
else
  row "run: inlet delivers the set rate" FAIL "delivered ${fd:-?} vs ${fa:-?} L, grid ${fg:-?}, faces ${ff:-?}; inlet_rate ${fr:-?} (run_flow*.log)"
fi
# 8h. (b) after the ramp (5-12 s): flow out = flow in within 0.5 %, the particles in the channel within 0.5 % of the full
#     channel, no water drawn back in at the outlet (under 1e-4 of the set rate).  Physics: 0 for all three (a rigid
#     conduit full of water; the grid's volume balance is exact).  The 0.5 % is a numerical tolerance for the
#     particles, which sample the water (measured 2026-11-23 at 300 mm: 0.25 % and 0.22 %; 30 s: 0.04 % and 0.22 %;
#     2026-11-24 at 500 mm and 0.2 L/s, 5-12 s: 0.29 % and 0.18 %; outlet_backflow there: 28 % of the rate drawn in).
#     outlet_backflow (every outlet face open: the wake of plate C draws in 23-33 % of the set rate through the outlet,
#     the channel loses 1.3 % of its particles) must fail it.
$W --scene channel --inlet 1 --time 12 --fps 10 --flow-from 5 --break outlet_backflow --state 0 --pictures 0 --quiet 1 --out "$OUT/run_flow_back" > "$OUT/run_flow_back.log" 2>&1
fo=$(num out_over_in "$OUT/run_flow.log"); fw=$(num water_dev_max "$OUT/run_flow.log"); fb=$(num back_rate_max_over_set "$OUT/run_flow.log")
fs=$(num outlet_shut_area_mean "$OUT/run_flow.log")
bo=$(num out_over_in "$OUT/run_flow_back.log"); bw=$(num water_dev_max "$OUT/run_flow_back.log"); bb=$(num back_rate_max_over_set "$OUT/run_flow_back.log")
if awk -v o="${fo:-0}" -v w="${fw:-1}" -v b="${fb:-1}" -v o2="${bo:-1}" -v w2="${bw:-0}" -v b2="${bb:-0}" \
   'function ab(x) { return x < 0 ? -x : x } BEGIN{ ok = ab(o - 1) <= 0.005 && w <= 0.005 && b <= 1e-4; bad = ab(o2 - 1) > 0.005 || w2 > 0.005 || b2 > 1e-4; exit !(ok && bad)}'; then
  row "run: flow out = flow in, none drawn in" PASS "out / in $fo, particles within $fw of full, drawn in $fb of set (outlet shut on $fs of its area); outlet_backflow: $bo, $bw, drawn in $bb"
else
  row "run: flow out = flow in, none drawn in" FAIL "out / in ${fo:-?}, particles ${fw:-?}, drawn in ${fb:-?}; outlet_backflow ${bo:-?} ${bw:-?} ${bb:-?} (run_flow*.log)"
fi
# 8i. (c) the empty channel started with the developed laminar duct flow everywhere, 4 s: the profile at 1/4, 1/2 and
#     3/4 of the length (averaged over 1-4 s) against the analytic one (White eq. 3-48).  Physics: unchanged (a steady
#     solution with walls that hold the water; the viscous time H^2 / nu is 1e4 s).  Limit 2 % rms of the mean speed,
#     from the walls' one-cell no-slip layer (item 4): it sits half a cell outside the wall, which moves the first row
#     of faces (7.8 % of the section) by up to the wall shear x half a cell (7.1 U / H x 1 mm = 0.071 U): 2.0 % rms;
#     the peak within 1 % of the analytic 2.094 x the mean.  Measured 2026-11-23: 1.1-1.2 % (free-slip walls 4.2 %).
#     flat_profile (the inlet and the start flat) must fail it.  INFO (do the walls hold the water, item 4): started
#     flat, the first face row (1 mm from the wall) at 3/4 of the length (375 mm), where the starting water stays until 12.5 s,
#     averaged over 2-3 and 4-5 s, against Rayleigh's layer erf(1 mm / 2 sqrt(nu t)): 0.35, 0.26 (a wall half a cell
#     further out: 0.63, 0.50; measured 2026-11-23 0.29-0.54 frame by frame, free-slip walls 0.59-0.87).
$W --scene channel --plates 0 --inlet 1 --start-flow 1 --time 4 --fps 10 --profile-check 1 --profile-from 1 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_prof" > "$OUT/run_prof.log" 2>&1
$W --scene channel --plates 0 --inlet 1 --start-flow 1 --time 4 --fps 10 --profile-check 1 --profile-from 1 --break flat_profile --state 0 --pictures 0 --quiet 1 --out "$OUT/run_prof_flat" > "$OUT/run_prof_flat.log" 2>&1
$W --scene channel --plates 0 --inlet 1 --start-flow 1 --profile flat --time 5 --fps 10 --profile-check 1 --profile-from 2 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_prof_stokes" > "$OUT/run_prof_stokes.log" 2>&1
prof_chk() { awk '/^PROFILE / { n++; for (i = 2; i <= NF; i++) { split($i, kv, "="); v[kv[1]] = kv[2] }
    e = v["rms_error_over_mean"]; p = v["peak_over_mean"] / v["analytic_peak_over_mean"]; if (e > m) m = e; d = p - 1; if (d < 0) d = -d; if (d > pm) pm = d;
    s = s sprintf("%s mm %.2f %%, ", v["x_mm"], 100 * e) }
    END { printf "%sworst peak %.2f %%%s", s, 100 * pm, (n == 3 && m <= 0.02 && pm <= 0.01) ? "" : " BAD" }' "$1"; }
pc=$(prof_chk "$OUT/run_prof.log"); pcb=$(prof_chk "$OUT/run_prof_flat.log")
ps=$(awk '/^PROFILE_FRAME/ && /x_mm=375 / { split($3, a, "="); t = a[2] + 0; split($6, b, "="); w = b[2] + 0
          if (t >= 1.999 && t <= 3.001) { s1 += w; n1++ } if (t >= 3.999 && t <= 5.001) { s2 += w; n2++ } }
          END { printf "%.2f %.2f", n1 ? s1 / n1 : 0, n2 ? s2 / n2 : 0 }' "$OUT/run_prof_stokes.log")
if echo "$pc" | grep -q -v BAD && echo "$pcb" | grep -q BAD; then
  row "run: developed profile kept" PASS "rms error $pc (limit 2 %, peak 1 %); flat_profile: BAD; INFO walls: first row $ps (Rayleigh 0.35 0.26)"
else
  row "run: developed profile kept" FAIL "$pc; flat_profile: ${pcb:-?} (run_prof*.log)"
fi
# 8j. (d) a spanwise Taylor vortex (3 cm/s at 10 mm, 100 mm before the outlet: x = 400 mm, mid-height) leaves through
#     the outlet of the empty channel started with the developed flow, 3 s, against the same in a channel 300 mm longer
#     (800 mm; 300 / 600 mm until 2026-11-24 with the vortex at 200 mm).  The outlet's disturbance (largest rms difference
#     of the depth-averaged velocity over 350-490 mm, the last 150-10 mm before the outlet) must stay
#     under 10 % of the vortex's own signal there (the largest rms difference with and without the vortex): a chosen
#     engineering bound, not physics (a perfect outlet gives 0; two identical runs differ by 0.02 mm/s).  Measured
#     2026-11-23: 0.36 against 7.3 mm/s (5 %).  outlet_closed (no outlet) must fail it.
for c in "s:0.5:--vortex 400,50,10,0.03" "l:0.8:--vortex 400,50,10,0.03" "n:0.5:" "x:0.5:--vortex 400,50,10,0.03 --break outlet_closed"; do
  tag=${c%%:*}; rest=${c#*:}; len=${rest%%:*}; extra=${rest#*:}
  $W --scene channel --plates 0 --inlet 1 --start-flow 1 --set TANK=$len,0.1,0.1 $extra --time 3 --fps 20 --probes "$OUT/vort_$tag.bin" --state 0 --pictures 0 --quiet 1 --out "$OUT/run_vort_$tag" > "$OUT/run_vort_$tag.log" 2>&1
done
vo=$($W --compare "$OUT/vort_s.bin,$OUT/vort_l.bin" --compare-x 350,490 --compare-t 0,3 --quiet 1 | grep -o -E "rms_diff_max_m_s=[0-9.eE+-]+" | cut -d= -f2)
vs=$($W --compare "$OUT/vort_s.bin,$OUT/vort_n.bin" --compare-x 350,490 --compare-t 0,3 --quiet 1 | grep -o -E "rms_diff_max_m_s=[0-9.eE+-]+" | cut -d= -f2)
vx=$($W --compare "$OUT/vort_x.bin,$OUT/vort_l.bin" --compare-x 350,490 --compare-t 0,3 --quiet 1 | grep -o -E "rms_diff_max_m_s=[0-9.eE+-]+" | cut -d= -f2)
if awk -v o="${vo:-1}" -v s="${vs:-0}" -v x="${vx:-0}" 'BEGIN{exit !(s > 0 && o <= 0.1 * s && x > 0.1 * s)}'; then
  row "run: vortex leaves through the outlet" PASS "outlet disturbance $vo m/s against the vortex's $vs (limit 10 %); outlet_closed: $vx"
else
  row "run: vortex leaves through the outlet" FAIL "outlet ${vo:-?} vs vortex ${vs:-?} m/s; outlet_closed ${vx:-?} (run_vort_*.log)"
fi
# 8k. (e) the three plates at the channel's rate (0.2 L/s) for 30 s (ramp 1 s, no state files): stable: no particle
#     faster than 5 x the mean speed through the plates' gap (0.182 m/s at 0.2 L/s), none through a plate (every particle followed), from 2 s flow out =
#     flow in and the particles within 0.5 % of the full channel, none drawn in.  The line adds the outlet's shut share
#     of its area (mean and worst; the faces where the wake of plate C would draw water in).  Measured 2026-11-23 at
#     300 mm: fastest 3.5 x, 0 through, out / in 1.0004, 0.22 %, shut 63 %; 2026-11-24 at 500 mm: fastest 3.8 x,
#     0 through, out / in 1.0008, 0.18 %, shut 17-20 % (worst 56-58 %); at 0.2 L/s see the step 10 report.  air_holes (gaps in the full channel counted
#     air) must fail it (5 s).  The same run carries the ink (plan step 9; the ink does not change the flow, row 8l).
$W --scene channel --inlet 1 --ink 1 --time 30 --fps 30 --track 1 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_flow30" > "$OUT/run_flow30.log" 2>&1
$W --scene channel --inlet 1 --time 5 --fps 10 --track 1 --break air_holes --state 0 --pictures 0 --quiet 1 --out "$OUT/run_flow30_b" > "$OUT/run_flow30_b.log" 2>&1
flow30() { awk '/^(CHANNEL|FLOW)/ { for (i = 2; i <= NF; i++) { split($i, kv, "="); v[kv[1]] = kv[2] } }
    END { o = v["out_over_in"] - 1; if (o < 0) o = -o; bad = !(v["fast_max_per_frame"] == 0 && v["crossings"] == 0 && v["duplicate_ids"] == 0 && o <= 0.005 && v["water_dev_max"] <= 0.005 && v["back_rate_max_over_set"] <= 1e-4 && v["fast_speed_m_s"] > 0);
      printf "fastest %s m/s (%s x gap), fast %s, through %s, out / in %s, particles %s, drawn in %s, outlet shut %s mean %s worst%s", v["max_speed_m_s"], v["max_over_ref"], v["fast_max_per_frame"], v["crossings"], v["out_over_in"], v["water_dev_max"], v["back_rate_max_over_set"], v["outlet_shut_area_mean"], v["outlet_shut_area_max"], bad ? " BAD" : "" }' "$1"; }
f30=$(flow30 "$OUT/run_flow30.log"); f30b=$(flow30 "$OUT/run_flow30_b.log")
if echo "$f30" | grep -q -v BAD && echo "$f30b" | grep -q BAD; then
  row "run: three plates 30 s" PASS "$f30; air_holes: BAD"
else
  row "run: three plates 30 s" FAIL "$f30; air_holes: ${f30b:-?} (run_flow30*.log)"
fi

# 8l-8q. ink as a pure colour (plan step 9, 2026-11-24): ports on the inlet face (default four, 4 x 4 mm, at 20 / 40 /
#     60 / 80 mm height, mid depth, colours 0 1 0 1) give the particles the inlet creates there ink 1 of their colour;
#     the solver never reads it (MACWater3D::Particle::ink0 / ink1).
# 8l. the flow is the same with and without ink.  CPU (bit-repeatable), a 40 mm channel, 0.4 s: the grid velocities
#     (probe file) identical to every bit.  Graphics card (not bit-repeatable), the 500 mm channel with the plates, 2 s:
#     the ink run differs from three runs without ink by at most 2 x the largest difference among those three (the
#     run-to-run spread; measured 2026-11-24: 0.12-0.77 mm/s among them, 0.34-0.78 against the ink run).  ink_seed
#     (each port also a nozzle of its own: the ink brings water) must fail both.  The card's runs keep the plates of step 9
#     (--plate-friction 0): with wall friction (step 11) the 2 s flow becomes more chaotic and its run-to-run spread
#     bimodal (2026-11-24, 15 pairs each: runs without ink 0.04-0.43 mm/s apart, runs with ink 0.07-0.97; without
#     friction 0.02-0.45 and 0.05-0.50), so the spread of three runs no longer bounds the noise; the ink cannot act on the
#     flow either way (the CPU part is identical to the bit).
CH="--scene channel --plates 0 --set TANK=0.04,0.1,0.1 --inlet 1 --backend cpu --time 0.4 --fps 10 --state 0 --pictures 0 --quiet 1"
$W $CH --probes "$OUT/ink_cpu_n.bin" --out "$OUT/run_ink_cpu_n" > "$OUT/run_ink_cpu_n.log" 2>&1
$W $CH --ink 1 --probes "$OUT/ink_cpu_i.bin" --out "$OUT/run_ink_cpu_i" > "$OUT/run_ink_cpu_i.log" 2>&1
$W $CH --ink 1 --break ink_seed --probes "$OUT/ink_cpu_s.bin" --out "$OUT/run_ink_cpu_s" > "$OUT/run_ink_cpu_s.log" 2>&1
GI="--scene channel --inlet 1 --plate-friction 0 --time 2 --fps 10 --state 0 --pictures 0 --quiet 1"
for t in a b c; do $W $GI --probes "$OUT/ink_g_$t.bin" --out "$OUT/run_ink_g_$t" > "$OUT/run_ink_g_$t.log" 2>&1; done
$W $GI --ink 1 --probes "$OUT/ink_g_i.bin" --out "$OUT/run_ink_g_i" > "$OUT/run_ink_g_i.log" 2>&1
$W $GI --ink 1 --break ink_seed --probes "$OUT/ink_g_s.bin" --out "$OUT/run_ink_g_s" > "$OUT/run_ink_g_s.log" 2>&1
pdiff() { $W --compare "$OUT/ink_g_$1.bin,$OUT/ink_g_$2.bin" --quiet 1 | grep -o -E "rms_diff_max_m_s=[0-9.eE+-]+" | cut -d= -f2; }
gs=$(for p in "a b" "a c" "b c"; do pdiff $p; done | sort -g | tail -1); gi=$(for p in a b c; do pdiff $p i; done | sort -g | tail -1); gx=$(pdiff a s)
cpu_same=0; [ -s "$OUT/ink_cpu_n.bin" ] && cmp -s "$OUT/ink_cpu_n.bin" "$OUT/ink_cpu_i.bin" && cpu_same=1
cpu_seed=0; [ -s "$OUT/ink_cpu_s.bin" ] && ! cmp -s "$OUT/ink_cpu_n.bin" "$OUT/ink_cpu_s.bin" && cpu_seed=1
if [ "$cpu_same" = 1 ] && [ "$cpu_seed" = 1 ] && awk -v s="${gs:-0}" -v i="${gi:-1}" -v x="${gx:-0}" 'BEGIN{exit !(s > 0 && i <= 2 * s && x > 2 * s)}'; then
  row "ink: flow unchanged" PASS "CPU grid velocities identical to the bit; card: ink run within $gi m/s of runs without (spread $gs, limit 2 x); ink_seed: CPU differs, card $gx"
else
  row "ink: flow unchanged" FAIL "CPU identical=$cpu_same ink_seed differs=$cpu_seed; card ink ${gi:-?} vs spread ${gs:-?}, ink_seed ${gx:-?} (run_ink_*.log)"
fi
# 8n-8o. the empty channel without viscosity and with free-slip walls (--viscosity-x 0 --wall-friction 0), started with
#     the flat inlet flow everywhere: the exact flow is uniform, 3 cm/s, so a streak stays where its port is and a
#     pulse moves at 3 cm/s.  (With water's viscosity the viscosity solve holds the walls no-slip whatever freeSlipWalls
#     says: the wall layers' displacement thickness 2 sqrt(nu t / pi), 3.9 mm at 12 s, pushes the outer streaks 2 mm
#     inwards and a pulse at mid height arrives 9 % early: physics of that flow, not the ink.)  Four continuous ports
#     and one pulsed port (y 50 mm, z 25 mm, colour 0, open 0.5-1.5 s), 15 s at 30 fps, at 0.3 L/s (3 cm/s: the ink
#     reaches 3/4 of the length within the 15 s; the speed is a setting of this test, not the scene's).
SI="--scene channel --plates 0 --inlet 1 --inlet-lps 0.3 --start-flow 1 --profile flat --wall-friction 0 --viscosity-x 0 --ink 1 --ink-port 20,50,4,4,0,0,0,0 --ink-port 40,50,4,4,1,0,0,0 --ink-port 60,50,4,4,0,0,0,0 --ink-port 80,50,4,4,1,0,0,0 --ink-port 50,25,4,4,0,0.5,1,100 --ink-check 1 --ink-check-from 13.5 --time 15 --state 0 --pictures 0 --quiet 1"
$W $SI --fps 30 --out "$OUT/run_streak" > "$OUT/run_streak.log" 2>&1
$W $SI --fps 10 --break ink_frame --out "$OUT/run_streak_f" > "$OUT/run_streak_f.log" 2>&1
$W $SI --fps 10 --break ink_unsorted --out "$OUT/run_streak_u" > "$OUT/run_streak_u.log" 2>&1
# 8n. the streaks at 1/4, 1/2, 3/4 of the length (averaged over 13.5-15 s, a one-cell slab): centre within 1 mm of the
#     port's, width (sqrt 12 x the rms, a uniform band) within 1 mm of the port's 4 mm: the particle spacing (8 per
#     2 mm cell: 1 mm).  Measured 2026-11-24: centre 0.05 mm, width 0.13 mm.  ink_frame (the ports placed in grid
#     instead of tank metres: 4 mm off in y and z) must fail it.
sc=$(num worst_centre_mm "$OUT/run_streak.log"); sw=$(num worst_width_error_mm "$OUT/run_streak.log"); scb=$(num worst_centre_mm "$OUT/run_streak_f.log")
ns=$(grep -c "^INK_STREAK x_mm" "$OUT/run_streak.log")
if [ "$ns" = 12 ] && awk -v c="${sc:-9}" -v w="${sw:-9}" -v b="${scb:-0}" 'BEGIN{exit !(c <= 1.0 && w <= 1.0 && b > 1.0)}'; then
  row "ink: straight streaks" PASS "12 streak sections: centre within $sc mm, width within $sw mm (limits 1 mm); ink_frame: centre $scb mm off"
else
  row "ink: straight streaks" FAIL "sections $ns, centre ${sc:-?} width ${sw:-?} mm; ink_frame ${scb:-?} (run_streak*.log)"
fi
# 8o. the pulse's middle passes 1/4, 1/2, 3/4 of the length at its middle's emission time + distance / 3 cm/s, within
#     one frame + the time to cross a cell (0.033 + 0.067 = 0.1 s).  Measured 2026-11-24: 12.5 ms.  ink_unsorted (the
#     particle sort leaves the ink where it was: the ink jumps between particles) must fail it.
pe=$(num worst_error_s "$OUT/run_streak.log"); pb=$(num worst_error_s "$OUT/run_streak_u.log"); pl=$(grep -o -E "frame_s=[0-9.]+ cell_over_speed_s=[0-9.]+" "$OUT/run_streak.log" | awk '{split($1,a,"="); split($2,b,"="); print a[2] + b[2]}')
if awk -v e="${pe:-9}" -v b="${pb:-0}" -v l="${pl:-0}" 'BEGIN{exit !(l > 0 && e <= l && b > l)}'; then
  row "ink: pulse arrival" PASS "3 stations: worst $pe s (limit $pl s = a frame + a cell / 3 cm/s); ink_unsorted: $pb s"
else
  row "ink: pulse arrival" FAIL "worst ${pe:-?} s, limit ${pl:-?}; ink_unsorted ${pb:-?} (run_streak*.log)"
fi
# 8m, 8p, 8q use the 30 s three-plate run of 8k (the default way a moved particle gets its ink) and 5 s runs with
#     the plates: keep (the other way), and the deliberate errors.
I5="--scene channel --inlet 1 --ink 1 --time 5 --fps 10 --state 0 --pictures 0 --quiet 1"
$W $I5 --ink-moved keep --out "$OUT/run_ink_keep" > "$OUT/run_ink_keep.log" 2>&1
$W $I5 --break ink_zero --out "$OUT/run_ink_zero" > "$OUT/run_ink_zero.log" 2>&1
$W $I5 --break ink_blend --out "$OUT/run_ink_blend" > "$OUT/run_ink_blend.log" 2>&1
inkv() { awk -v k="$1" '/^INK / { for (i = 2; i <= NF; i++) { split($i, kv, "="); if (kv[1] == k) v = kv[2] } } END { print v }' "$2"; }
# 8m. ink put in = ink inside + ink that left, per colour, every frame.  keep (a moved particle takes the deleted one's
#     ink): exact, 0 particles.  nearest (the default since 2026-11-24, it copies the nearest particle in the new
#     cell): not exact by design; its largest gap is reported, not judged (measured 2026-11-24, 30 s: INK_NEAREST_GAP).
#     ink_zero (a moved particle loses its ink) must fail the exact check.
bk=$(inkv residual_max "$OUT/run_ink_keep.log"); bz=$(inkv residual_max "$OUT/run_ink_zero.log")
bn=$(inkv residual_max "$OUT/run_flow30.log"); be=$(inkv emitted "$OUT/run_flow30.log")
if [ "$bk" = "0,0" ] && [ -n "${bz:-}" ] && [ "$bz" != "0,0" ]; then
  row "ink: bookkeeping" PASS "keep 5 s: gap 0,0 particles; INFO default (nearest) 30 s: gap $bn of $be put in; ink_zero: $bz"
else
  row "ink: bookkeeping" FAIL "keep gap ${bk:-?}, ink_zero ${bz:-?}; nearest ${bn:-?} of ${be:-?} (run_ink_*.log, run_flow30.log)"
fi
# 8p. the colours stay apart: no particle holds both colours or a part of one (each holds 0 or 1 of one colour), in the
#     30 s run and in keep; with keep the particles holding ink are exactly the ink put in minus the ink that left (no
#     ink appears from nowhere).  ink_blend (a moved particle takes the mean of the deleted and the nearest) must fail.
cm=$(inkv mixed_max "$OUT/run_flow30.log"); cf=$(inkv fractional_max "$OUT/run_flow30.log")
km=$(inkv mixed_max "$OUT/run_ink_keep.log"); kf=$(inkv fractional_max "$OUT/run_ink_keep.log"); kg=$(inkv inked_vs_book_max "$OUT/run_ink_keep.log")
xm=$(inkv mixed_max "$OUT/run_ink_blend.log"); xf=$(inkv fractional_max "$OUT/run_ink_blend.log")
if [ "$cm" = 0 ] && [ "$cf" = 0 ] && [ "$km" = 0 ] && [ "$kf" = 0 ] && [ "$kg" = 0 ] && [ -n "${xf:-}" ] && { [ "${xm:-0}" != 0 ] || [ "$xf" != 0 ]; }; then
  row "ink: colours separate" PASS "30 s: 0 mixed, 0 partial; keep: 0, 0, inked = put in - left; ink_blend: $xm mixed, $xf partial"
else
  row "ink: colours separate" FAIL "30 s mixed ${cm:-?} partial ${cf:-?}; keep ${km:-?} ${kf:-?} ${kg:-?}; ink_blend ${xm:-?} ${xf:-?} (run_flow30.log, run_ink_*.log)"
fi
# 8q. no holes in the streaks: inside a streak (a cell holding ink with inked cells on both sides along one axis),
#     before the first plate (up to 10 mm short of it, where the plates' wake has not stretched the streaks), the share
#     of the particles that hold no ink, the worst frame from 2 s on.  A regression guard, not physics (physics: 0; the
#     streak's edge cells are only partly inked, which alone gives about 0.27): limit 0.50, measured 2026-11-24 at
#     0.2 L/s: 0.29 at 5 s, rising to 0.42-0.44 after 14 s (the water held in front of plate A stretches the ink).  The
#     whole channel is reported too (the wake thins the streaks below the particle spacing: 0.6 at 30 s, a model
#     limit).  ink_skip (a port inks only every other particle: 0.60 at 5 s) must fail it.
$W $I5 --break ink_skip --out "$OUT/run_ink_skip" > "$OUT/run_ink_skip.log" 2>&1
hm=$(inkv holes_share_max "$OUT/run_flow30.log"); ha=$(inkv holes_all_max "$OUT/run_flow30.log"); hz=$(inkv holes_share_max "$OUT/run_ink_skip.log")
if awk -v a="${hm:-1}" -v b="${hz:-0}" 'BEGIN{exit !(a <= 0.50 && b > 0.50)}'; then
  row "ink: no holes" PASS "30 s, before plate A: worst $hm (limit 0.50); INFO whole channel $ha; ink_skip: $hz"
else
  row "ink: no holes" FAIL "30 s before plate A worst ${hm:-?} (limit 0.50), whole ${ha:-?}; ink_skip ${hz:-?} (run_flow30.log, run_ink_skip.log)"
fi
# 8r. the solver's own damping (plan step 10, 2026-11-24; fixed 2026-11-25): the Taylor-Green pattern (vortices of 16
#     cells = 32 mm, 3 cm/s) in a closed box full of water (128 x 128 x 16 mm), no gravity, walls without friction (also
#     in the viscosity solve, Params::viscositySlipWalls), 5 s.  Physics: the energy falls as exp(-4 nu (pi/a)^2 t) with
#     nu = water.  Until 2026-11-25 the fit gave 3.29 x water (card 3.2911-3.2925, CPU 3.2925; guard 3.35) and it rose
#     as the step shrank.  With the fixes after step 14 (Water3DRun --solver-fixes, on in a full box: the pressure
#     reflection, the transfer compensation, particles up to the walls, the density correction on the particles only,
#     affine reseeding) it is 1.12 x water on the card and 1.123 on the CPU (measured 2026-11-25; 1.20 / 1.12 / 1.10 at
#     20 / 10 / 5 ms at the plates' gap speed).  Judged: at most 1.16 x water (a regression guard: measured + 4 %; the
#     brief's target was 2) at the 20 ms cap AND at a 5 ms cap (it must not rise as the step shrinks), at least 1 x
#     (physics: damping only adds), no energy above the start (1e-3), CPU within 1 % of the card, and the method check:
#     set 100 x water, the fit returns it within 5 % (the formula; measured 97.5).  pic (pure PIC transfer, the most
#     damping carrier) must fail it (51 x), and --solver-fixes 0 must give the solver before (3.22-3.35 x).
TB="--scene box --tg 16,0.03 --time 5 --fps 10 --state 0 --pictures 0 --quiet 1"
for t in 1 2 3; do $W $TB --out "$OUT/run_tg_$t" > "$OUT/run_tg_$t.log" 2>&1; done
$W $TB --backend cpu --out "$OUT/run_tg_cpu" > "$OUT/run_tg_cpu.log" 2>&1
$W $TB --viscosity-x 100 --out "$OUT/run_tg_100" > "$OUT/run_tg_100.log" 2>&1
$W $TB --break pic --out "$OUT/run_tg_pic" > "$OUT/run_tg_pic.log" 2>&1
$W $TB --dt-max 0.005 --out "$OUT/run_tg_5ms" > "$OUT/run_tg_5ms.log" 2>&1
$W $TB --solver-fixes 0 --out "$OUT/run_tg_old" > "$OUT/run_tg_old.log" 2>&1
tg1=$(num nu_eff_over_water "$OUT/run_tg_1.log"); tg2=$(num nu_eff_over_water "$OUT/run_tg_2.log"); tg3=$(num nu_eff_over_water "$OUT/run_tg_3.log")
tgc=$(num nu_eff_over_water "$OUT/run_tg_cpu.log"); tgh=$(num nu_eff_over_water "$OUT/run_tg_100.log"); tgp=$(num nu_eff_over_water "$OUT/run_tg_pic.log")
tg5=$(num nu_eff_over_water "$OUT/run_tg_5ms.log"); tgo=$(num nu_eff_over_water "$OUT/run_tg_old.log")
tgr=$(for f in 1 2 3 cpu 5ms; do num energy_rise_max "$OUT/run_tg_$f.log"; done | sort -g | tail -1)
if awk -v a="${tg1:-9}" -v b="${tg2:-9}" -v c="${tg3:-9}" -v u="${tgc:-0}" -v h="${tgh:-0}" -v p="${tgp:-0}" -v r="${tgr:-1}" -v s="${tg5:-9}" -v o="${tgo:-0}" \
   'function ab(x) { return x < 0 ? -x : x } BEGIN{ m = a; if (b > m) m = b; if (c > m) m = c; n = a; if (b < n) n = b; if (c < n) n = c;
      exit !(m <= 1.16 && n >= 1.0 && s <= 1.16 && s >= 1.0 && r <= 1e-3 && ab(u / a - 1) <= 0.01 && ab(h / 100 - 1) <= 0.05 && p > 1.16 && o >= 3.22 && o <= 3.35) }'; then
  row "damping: Taylor-Green" PASS "card $tg1 $tg2 $tg3 x water (guard 1.16, physics 1), 5 ms step $tg5, CPU $tgc; rise $tgr; 100 x water fits $tgh; pic: $tgp; fixes off: $tgo (3.29 before)"
else
  row "damping: Taylor-Green" FAIL "card ${tg1:-?} ${tg2:-?} ${tg3:-?}, 5 ms ${tg5:-?}, CPU ${tgc:-?}, rise ${tgr:-?}, 100 x fits ${tgh:-?}, pic ${tgp:-?}, fixes off ${tgo:-?} (run_tg_*.log)"
fi

# 8s-8w. wall friction on SDF solids (plan step 11, 2026-11-24; SolidSpec::wallFriction, on for the channel's plates by
#     default, Water3DRun --plate-friction 0 = before).  The viscosity solve puts the no-slip wall at the solid's true
#     surface (Gibou, Fedkiw, Cheng, Kang 2002: a face whose stencil neighbour lies across the surface takes the wall at
#     theta dx with the weight 1 / theta, theta >= Params::frictionThetaMin = 0.1, a numerical device), and the faces in
#     the solid carry the velocity mirrored through its surface for the transfer back to the particles.  Tested in a slot
#     between two SDF plates, 2D (free-slip front and back walls), the flow through a nozzle in front of its mouth and
#     the p = 0 outlet (Water3DRun --scene slot, tools/water3d_slot.h).
# 8s. plate flow: Poiseuille flow between plates tilted 0, 30, 60 degrees to the grid (gap 20 mm = 10 cells, 2 cm/s),
#     100 x water so the solver's own damping is a small share, a 5 ms step (the viscosity-then-pressure splitting
#     leaves about G dt of extra speed at a wall: 4-6 % of the mean speed at 20 ms and 100 x water, under 0.1 % in this
#     flow with water's viscosity; first order in dt, see the step 11 report), the faces averaged over 3-9 s.  Physics: the
#     parabola U(n) = 6 Um (n / h)(1 - n / h) exactly.  Limits (mine, not physics): every face's rms error and the
#     profile binned by the distance from the plates each at most 2 % of the mean speed, the peak within 2 % of 1.5 Um,
#     the particles in the first half cell at most 2 x the exact speed there.  Measured 2026-11-24: faces 1.0-1.1 %,
#     bins 0.7-1.3 %, peak 1.480-1.491, first half cell 1.1-1.5 x; before step 11 (--plate-friction 0) 10.6-12.4 %,
#     3.9-9.7 x.  friction_staircase (theta = 1: the wall a whole cell out, as the closed faces were) must fail at every
#     angle; friction_free_mirror (the faces in the plate keep the free-slip value) must fail at 30 degrees.
SL="--scene slot --dt-max 0.005 --viscosity-x 100 --time 9 --fps 20 --slot-from 3 --state 0 --pictures 0 --quiet 1"
for a in 0 30 60; do
  $W $SL --slot-angle $a --out "$OUT/run_slot_$a" > "$OUT/run_slot_$a.log" 2>&1
  $W $SL --slot-angle $a --break friction_staircase --out "$OUT/run_slot_st_$a" > "$OUT/run_slot_st_$a.log" 2>&1
done
$W $SL --slot-angle 30 --break friction_free_mirror --out "$OUT/run_slot_fm" > "$OUT/run_slot_fm.log" 2>&1
slot_chk() { awk '/^SLOT_PARTICLES/ { for (i = 2; i <= NF; i++) { split($i, kv, "="); v[kv[1]] = kv[2] } split(v["d_cells"], d, ",");
                 if (d[2] + 0 <= 0.5 && v["particles"] + 0 >= 100 && v["speed_over_exact"] + 0 > pw) pw = v["speed_over_exact"] + 0 }
               /^SLOT_STEADY/ { for (i = 2; i <= NF; i++) { split($i, kv, "="); w[kv[1]] = kv[2] } }
               END { r = w["profile_rms_over_mean"]; b = w["bins_rms_over_mean"]; pk = w["peak_over_mean"] / 1.5 - 1; if (pk < 0) pk = -pk
                     bad = !(r != "" && r <= 0.02 && b <= 0.02 && pk <= 0.02 && pw <= 2.0)
                     printf "faces %.2f %% bins %.2f %% peak %.4f wall %.2f x%s", 100 * r, 100 * b, w["peak_over_mean"], pw, bad ? " BAD" : "" }' "$1"; }
s0=$(slot_chk "$OUT/run_slot_0.log"); s30=$(slot_chk "$OUT/run_slot_30.log"); s60=$(slot_chk "$OUT/run_slot_60.log")
t0=$(slot_chk "$OUT/run_slot_st_0.log"); t30=$(slot_chk "$OUT/run_slot_st_30.log"); t60=$(slot_chk "$OUT/run_slot_st_60.log"); fm=$(slot_chk "$OUT/run_slot_fm.log")
if echo "$s0 $s30 $s60" | grep -q -v BAD && echo "$t0" | grep -q BAD && echo "$t30" | grep -q BAD && echo "$t60" | grep -q BAD && echo "$fm" | grep -q BAD; then
  row "friction: plate flow 0/30/60 deg" PASS "0: $s0; 30: $s30; 60: $s60 (limits 2 %, 2 %, 2 %, 2 x); staircase: $t0 | $t30 | $t60; free_mirror 30: $fm"
else
  row "friction: plate flow 0/30/60 deg" FAIL "0: $s0; 30: $s30; 60: $s60; staircase: ${t0:-?} | ${t30:-?} | ${t60:-?}; free_mirror: ${fm:-?} (run_slot_*.log)"
fi
# 8t. tilt independence (the same runs): the three angles' peaks within 2 % of each other (the solver's remaining share at
#     100 x water: the start-up below fits the viscosity within -18 / +4 %, the step 10 Taylor-Green box gave 98.5 x for
#     100 x) and their wall positions (the parabola fitted through the faces) within 0.1 cell of each other.  Limits mine.
#     Measured 2026-11-24: peaks 1.4799 / 1.4907 / 1.4910, walls -0.03 / +0.01 / -0.01 cells.  friction_staircase (its
#     wall error depends on the angle: -0.32 / -0.16 / -0.18 cells) must fail.
tilt_chk() { awk 'FNR == 1 { f++ } /^SLOT_STEADY/ { for (i = 2; i <= NF; i++) { split($i, kv, "="); w[kv[1]] = kv[2] }
                   p[f] = w["peak_over_mean"] + 0; o[f] = 0.5 * (w["wall_offset_lo_cells"] + w["wall_offset_hi_cells"]) }
                 END { pl = p[1]; ph = p[1]; ol = o[1]; oh = o[1]; for (k = 2; k <= 3; k++) { if (p[k] < pl) pl = p[k]; if (p[k] > ph) ph = p[k]; if (o[k] < ol) ol = o[k]; if (o[k] > oh) oh = o[k] }
                       bad = !(f == 3 && pl > 0 && (ph - pl) / 1.5 <= 0.02 && oh - ol <= 0.1)
                       printf "peaks %.4f..%.4f, walls %.3f..%.3f cells%s", pl, ph, ol, oh, bad ? " BAD" : "" }' "$@"; }
ti=$(tilt_chk "$OUT/run_slot_0.log" "$OUT/run_slot_30.log" "$OUT/run_slot_60.log")
tb=$(tilt_chk "$OUT/run_slot_st_0.log" "$OUT/run_slot_st_30.log" "$OUT/run_slot_st_60.log")
if echo "$ti" | grep -q -v BAD && echo "$tb" | grep -q BAD; then
  row "friction: tilt independence" PASS "$ti (limits 2 %, 0.1 cell); staircase: $tb"
else
  row "friction: tilt independence" FAIL "$ti; staircase: ${tb:-?} (run_slot_*.log)"
fi
# 8u. start-up next to the plates (Stokes' first problem, the box walls' check of 8i for a tilted wall): the slot (gap
#     40 mm, 1 cm/s) runs 1.5 s without viscosity and with free-slip plates (a uniform core), then both switch on; the
#     faces binned by the distance from the plates against the exact 1D solution (the flow rate held by the inlet), the
#     viscosity fitted to the bins over 0.1-0.4 and 0.4-0.8 s.  100 x water, 5 ms step.  Limits (mine): the fitted
#     viscosity within 25 % of the set one in both windows, the first cell within 0.8-1.25 of the exact speed, at every
#     angle.  Measured 2026-11-24: 0.82-1.04, 0.88-1.05; before step 11 0.48-0.51, 1.97-1.99.  friction_staircase must
#     fail (0.69-0.78, 1.27-1.42).  INFO (how well a wall layer about 3 cells thick is resolved at 2 mm): the same with
#     water's viscosity and the 20 ms step, 2-3 and 4-5 s after the start (layer 5-8 mm = 2.5-4 cells): measured the
#     layer grows as with 2.1-3.3 x water's viscosity (the solver's own damping, plan step 10: 3.3 x in the bulk), the
#     first cell at 0.52-0.68 of the exact speed; friction off 2.1-2.5 x too fast (no wall layer).
SU="--scene slot --slot-start 1 --slot-gap-mm 40 --slot-speed 0.01 --state 0 --pictures 0 --quiet 1"
for a in 0 30 60; do
  $W $SU --slot-angle $a --viscosity-x 100 --dt-max 0.005 --time 2.3 --fps 50 --slot-windows 0.1,0.4,0.4,0.8 --out "$OUT/run_su_$a" > "$OUT/run_su_$a.log" 2>&1
done
$W $SU --slot-angle 30 --viscosity-x 100 --dt-max 0.005 --time 2.3 --fps 50 --slot-windows 0.1,0.4,0.4,0.8 --break friction_staircase --out "$OUT/run_su_st" > "$OUT/run_su_st.log" 2>&1
$W $SU --slot-angle 30 --time 7.5 --fps 10 --slot-windows 2,3,4,5 --out "$OUT/run_su_water" > "$OUT/run_su_water.log" 2>&1
su_chk() { awk '/^SLOT_STARTUP/ { for (i = 2; i <= NF; i++) { split($i, kv, "="); w[kv[1]] = kv[2] } }
                END { n1 = w["nu_fit_over_set_win1"] + 0; n2 = w["nu_fit_over_set_win2"] + 0; c1 = w["first_cell_win1"] + 0; c2 = w["first_cell_win2"] + 0
                      bad = !(n1 >= 0.75 && n1 <= 1.25 && n2 >= 0.75 && n2 <= 1.25 && c1 >= 0.8 && c1 <= 1.25 && c2 >= 0.8 && c2 <= 1.25)
                      printf "viscosity %.2f %.2f x set, first cell %.2f %.2f%s", n1, n2, c1, c2, bad ? " BAD" : "" }' "$1"; }
u0=$(su_chk "$OUT/run_su_0.log"); u30=$(su_chk "$OUT/run_su_30.log"); u60=$(su_chk "$OUT/run_su_60.log"); ub=$(su_chk "$OUT/run_su_st.log")
uw=$(awk '/^SLOT_STARTUP/ { for (i = 2; i <= NF; i++) { split($i, kv, "="); w[kv[1]] = kv[2] } } END { printf "viscosity %.2f %.2f x water, first cell %.2f %.2f", w["nu_fit_over_set_win1"], w["nu_fit_over_set_win2"], w["first_cell_win1"], w["first_cell_win2"] }' "$OUT/run_su_water.log")
if echo "$u0 $u30 $u60" | grep -q -v BAD && echo "$ub" | grep -q BAD; then
  row "friction: start-up at the plates" PASS "100 x water, 0: $u0; 30: $u30; 60: $u60 (limits 0.75-1.25, 0.8-1.25); staircase: $ub; INFO water 30 deg: $uw"
else
  row "friction: start-up at the plates" FAIL "0: $u0; 30: $u30; 60: $u60; staircase: ${ub:-?} (run_su_*.log)"
fi
# 8v. convergence (the plate flow of 8s at 4, 2 and 1 mm cells: 5, 10 and 20 cells across the gap): the shape of the
#     profile (the bins scaled to the gap's own mean speed) must improve from 4 to 2 mm at every angle and stay within
#     8s's 2 % at 1 mm; the values and the observed orders are printed.  Measured 2026-11-24: 1.5-1.6 % at 4 mm, 0.2-0.7 %
#     at 2 mm (order 1.2 / 2.6 / 2.8 at 0 / 30 / 60 deg), 0.5-0.8 % at 1 mm: from 2 to 1 mm it does NOT fall further
#     (other errors take over at that level: the viscosity / pressure splitting, particle noise, and a 1-2 % flow deficit
#     in the window at 1 mm that appears with friction on and off alike; see the step 11 report); friction off at 1 mm:
#     6.8-7.0 %.  The 4 mm tilted slot also carries 3-5 % too much in its core (the cut faces of 5 cells across).
for a in 0 30 60; do for c in 4 1; do
  $W $SL --slot-angle $a --set CELL_MM=$c --out "$OUT/run_slot_c${c}_$a" > "$OUT/run_slot_c${c}_$a.log" 2>&1
done; done
cv=""; cvb=0
for a in 0 30 60; do
  e4=$(num shape_rms_over_mean "$OUT/run_slot_c4_$a.log"); e2=$(num shape_rms_over_mean "$OUT/run_slot_$a.log"); e1=$(num shape_rms_over_mean "$OUT/run_slot_c1_$a.log")
  cv="$cv$a deg: $(awk -v a="${e4:-0}" -v b="${e2:-0}" -v c="${e1:-0}" 'BEGIN{ o1 = (a > 0 && b > 0) ? log(a / b) / log(2) : 0; o2 = (b > 0 && c > 0) ? log(b / c) / log(2) : 0; printf "%.2f %.2f %.2f %% (order %.1f, %.1f)", 100 * a, 100 * b, 100 * c, o1, o2 }'); "
  awk -v a="${e4:-0}" -v b="${e2:-1}" -v c="${e1:-1}" 'BEGIN{ exit !(a > b && c <= 0.02) }' || cvb=1
done
if [ "$cvb" -eq 0 ]; then row "friction: convergence 4/2/1 mm" PASS "profile shape, 4 / 2 / 1 mm: $cv(4 -> 2 must fall, 1 mm at most 2 %)"; else row "friction: convergence 4/2/1 mm" FAIL "$cv(run_slot_c*.log)"; fi
# 8w. friction off is the code before step 11: the CPU runs (bit-repeatable) of the channel with its plates and the inlet
#     (0.4 s), the slot (1 s) and the glass (0.2 s) with friction off reproduce the hashes of every particle and of the
#     grid recorded with the code before the change (channel and glass also with the original source, 2026-11-24).
#     friction_all_solids (every solid holds the water, also one with friction off) must change the glass.
#     Since plan step 13 (2026-11-25) the channel and the slot also run with --inlet-density-fix 0 (the inlet's density fix
#     off: Params::inflowParticlesToFace and densityMeanWithOutlet as before), so these hashes are the code before steps 11
#     AND 13 (checked 2026-11-25: identical); the glass has no inflow face on the border and no outlet (unchanged either way).
#     Since the fixes after step 14 (2026-11-25) the channel and the slot also run with --solver-fixes 0 (the fixes are
#     on by default where the box is full of water), so the hashes are still those of the code before steps 11, 13 and
#     the fixes (checked 2026-11-25: identical); the glass has a free surface, the fixes are off there by default.
H1=$($W --scene channel --inlet 1 --backend cpu --time 0.4 --fps 10 --plate-friction 0 --inlet-density-fix 0 --solver-fixes 0 --hash 1 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_hash_ch" 2>&1 | grep -E "^HASH" | cut -d" " -f2-3)
H2=$($W --scene slot --slot-angle 30 --backend cpu --viscosity-x 100 --time 1 --fps 10 --plate-friction 0 --inlet-density-fix 0 --solver-fixes 0 --hash 1 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_hash_sl" 2>&1 | grep -E "^HASH" | cut -d" " -f2-3)
H3=$($W --scene glass --backend cpu --time 0.2 --fps 10 --hash 1 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_hash_gl" 2>&1 | grep -E "^HASH" | cut -d" " -f2-3)
H4=$($W --scene glass --backend cpu --time 0.2 --fps 10 --hash 1 --break friction_all_solids --state 0 --pictures 0 --quiet 1 --out "$OUT/run_hash_gb" 2>&1 | grep -E "^HASH" | cut -d" " -f2-3)
# H3 (glass) re-recorded 2026-12-04: the CPU pressure solve no longer re-applies a stale warm start when the right-hand
# side is under the tolerance (bug scan P2-N1; was particles=1fb1d41d2ff1f32b grid=4fe630bc5489f5ed).  H1, H2 unchanged.
if [ "$H1" = "particles=db766ea7c4af19d8 grid=7f429b835eaed54d" ] && [ "$H2" = "particles=19a43cf163cc34c0 grid=eec102070abf5201" ] \
   && [ "$H3" = "particles=c5297214fc54cb10 grid=d55bda2113783638" ] && [ -n "$H4" ] && [ "$H4" != "$H3" ]; then
  row "friction off: as before (CPU, bits)" PASS "channel, slot, glass identical to the recorded hashes; friction_all_solids: glass differs"
else
  row "friction off: as before (CPU, bits)" FAIL "channel ${H1:-?}, slot ${H2:-?}, glass ${H3:-?}, all_solids ${H4:-?} (run_hash_*)"
fi

# 8x. smooth-flow benchmarks with exact or published answers (plan step 12, 2026-11-24; tools/smooth_bench.sh, the limits
#     written down before the results in reports/step12-smooth-benchmarks-2026-11-24.md).  --gate runs, in about 14
#     minutes: the duct at the method setting (100 x water, 5 ms) with the density projection off (profile vs White eq.
#     3-48 within 2 %, peak 1 %, pressure gradient vs f Re = 56.908 within 0.95-1.07, mine; visc_half must fail), the carried
#     vortex at 10 x water (carried, with the inlet's background motion in its window removed, vs standing within 10 %;
#     standing 1.0-1.35 x set; mine; pic must fail), water at rest in
#     the channel with its plates (dp/dy = g within 0.1 %, rms of p - hydrostatic under 0.1 % of g H, speeds as 8e; mine;
#     rest_gravity must fail), and GUARDS (measured + max(3 x spread, 5 %), not physics): the entrance length at the method
#     setting (0.92 of Durst et al. 2005: it FAILS the published limit of 5.5 %, a finding, guarded so it cannot get worse;
#     visc_half must leave the band) and the production rows (duct
#     profile, plate-flow shape 0/30/60, entrance length, standing vortex; flat_profile / friction_free_mirror / pic must
#     break them).  The full benchmark (55 min) is
#     tools/smooth_bench.sh without --gate.  The duct as is (density projection on) is printed as INFO: at 5 ms it carries
#     0.93 Q right after the inlet (the finding of step 12).
timeout -k 30 $((2 * ROW_LIMIT)) tools/smooth_bench.sh --gate --out "$OUT/smooth" > "$OUT/smooth.log" 2>&1
sn=0
while IFS='|' read -r sname sverdict stext; do
  sn=$((sn + 1)); row "${sname#SMOOTH_ROW }" "$sverdict" "$stext"
done < <(grep "^SMOOTH_ROW" "$OUT/smooth.log")
if ! grep -q "^SMOOTH_SUMMARY" "$OUT/smooth.log" || [ "$sn" -lt 8 ]; then row "smooth benchmarks" FAIL "$sn rows, no summary (smooth.log)"; fi
# 8y. the density projection at an inlet (plan step 13, 2026-11-25; reports/step13-obstacle-benchmarks-2026-11-25.md).
#     Step 12 found the device moving the flow along a conduit (0.93 Q behind the inlet rising to 1.015 Q at 5 ms; its
#     pressure 26 x the laminar drop at water): particles held half a cell off the inflow face left the first cell 0.61
#     full, the projection answered with a sink and its global mean term spread a uniform expansion.  Fix (both backends,
#     default on): particles may sit between an inflow face on the border and the half cell, the three cells behind it
#     relax only pile-ups (as surface cells), with an outlet the global mean term acts only beyond +-5e-4 (its noise-level
#     part put 10 x the laminar pressure drop into a duct; a full drop of the term let the slot's one-sided corrections
#     add volume and failed row 8s at 0 deg).  The empty duct (developed start), the
#     density projection ON: the flow through every 10 mm section within 0.2 % of Q (the brief's limit), at the method
#     setting (100 x water, 5 ms; also the profile 2 % / peak 1 % / G 0.95-1.07 of row 8x) and at production (water, 20 ms;
#     also G measurable: its standard error at most 10 % of the exact laminar gradient).  --inlet-density-fix 0 (the
#     solver before) must fail the method run.  The CPU hashes with the fix on (channel and slot as 8w, friction off) are
#     recorded here (2026-11-25); the glass's are 8w's.  Since the fixes after step 14 these two hash runs and the
#     "fix off" run carry --solver-fixes 0 (step 13's solver: with the fixes on the density correction moves the particles
#     only, so the flow through every section is exact with or without the inlet fix); the method and the production run
#     are the solver as it is now.
DD="--scene channel --plates 0 --inlet 1 --start-flow 1 --profile-check 1 --profile-from 1 --dp-check 1 --check-from 1 --flux-x 1 --state 0 --pictures 0 --quiet 1"
$W $DD --viscosity-x 100 --dt-max 0.005 --time 3 --fps 30 --out "$OUT/run_dfix_m" > "$OUT/run_dfix_m.log" 2>&1
$W $DD --time 4 --fps 10 --out "$OUT/run_dfix_p" > "$OUT/run_dfix_p.log" 2>&1
$W $DD --viscosity-x 100 --dt-max 0.005 --time 3 --fps 30 --inlet-density-fix 0 --solver-fixes 0 --out "$OUT/run_dfix_old" > "$OUT/run_dfix_old.log" 2>&1
dfix() { awk -v prod="$2" '/^FLUX_X/ { split($3, a, "="); f = a[2] + 0; if (n == 0 || f < lo) lo = f; if (n == 0 || f > hi) hi = f; n++ }
                /^PROFILE x_mm/ { for (i = 2; i <= NF; i++) { split($i, kv, "="); if (kv[1] == "rms_error_over_mean" && kv[2] + 0 > rms) rms = kv[2] + 0; if (kv[1] == "peak_over_mean") { d = kv[2] / 2.0944 - 1; if (d < 0) d = -d; if (d > pk) pk = d } } }
                /^DUCT_DP/ { for (i = 2; i <= NF; i++) { split($i, kv, "="); if (kv[1] == "G_over_exact") G = kv[2] + 0; if (kv[1] == "sem_over_exact") se = kv[2] + 0 } }
                END { bad = !(n > 40 && lo >= 0.998 && hi <= 1.002 && rms <= 0.02 && pk <= 0.01 && G >= 0.95 && G <= 1.07 && (prod == 0 || se <= 0.1))
                      printf "flux %.5f..%.5f Q, profile %.2f %%, peak %.2f %%, G %.4f +- %.4f%s", lo, hi, 100 * rms, 100 * pk, G, se, bad ? " BAD" : "" }' "$1"; }
dm=$(dfix "$OUT/run_dfix_m.log" 0); dp=$(dfix "$OUT/run_dfix_p.log" 1); dold=$(dfix "$OUT/run_dfix_old.log" 0)
H5=$($W --scene channel --inlet 1 --backend cpu --time 0.4 --fps 10 --plate-friction 0 --solver-fixes 0 --hash 1 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_hash_ch13" 2>&1 | grep -E "^HASH" | cut -d" " -f2-3)
H6=$($W --scene slot --slot-angle 30 --backend cpu --viscosity-x 100 --time 1 --fps 10 --plate-friction 0 --solver-fixes 0 --hash 1 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_hash_sl13" 2>&1 | grep -E "^HASH" | cut -d" " -f2-3)
if echo "$dm $dp" | grep -q -v BAD && echo "$dold" | grep -q BAD && [ "$H5" = "particles=c6c39c00f096c133 grid=fd30cec50ddd0a6a" ] \
   && [ "$H6" = "particles=23757f5a4d7a6331 grid=2a57285d7d256a35" ]; then
  row "density projection at the inlet" PASS "method: $dm; production: $dp (limits flux 0.2 %, profile 2 %, peak 1 %, G 0.95-1.07, production G error 10 %); fix off: $dold; CPU hashes with the fix as recorded"
else
  row "density projection at the inlet" FAIL "method: $dm; production: $dp; fix off: $dold; hashes ${H5:-?} / ${H6:-?} (run_dfix_*.log, run_hash_*13)"
fi
# 8z. obstacle benchmarks (plan step 13, 2026-11-25; tools/obstacle_bench.sh, the limits written down before the results
#     in reports/step13-obstacle-benchmarks-2026-11-25.md).  --gate runs, in about 15 minutes: the force meter at rest
#     (buoyancy, exact; rest_gravity must fail), Schaefer & Turek's 2D-1 (Re 20: cD, La, dp, cL; visc_half must fail) and
#     2D-2 (Re 100: St, cD max, cL max, dp; pic must fail) at the method setting (1 mm, 5 ms, the viscosity for the exact
#     Re), and guards (measured + spread, NOT physics) on the production cylinder (water, 2 mm, 20 ms) and on the dataset
#     channel's plate wakes (pic must fail them).  The onset of shedding, the inclined plate, the CPU against the card and
#     the convergence of the meter are in tools/obstacle_bench.sh without --gate.
timeout -k 30 $((2 * ROW_LIMIT)) tools/obstacle_bench.sh --gate --out "$OUT/obstacle" > "$OUT/obstacle.log" 2>&1
on=0
while IFS='|' read -r oname overdict otext; do
  on=$((on + 1)); row "${oname#OBSTACLE_ROW }" "$overdict" "$otext"
done < <(grep "^OBSTACLE_ROW" "$OUT/obstacle.log")
if ! grep -q "^OBSTACLE_SUMMARY" "$OUT/obstacle.log" || [ "$on" -lt 5 ]; then row "obstacle benchmarks" FAIL "$on rows, no summary (obstacle.log)"; fi

# 8zz. the fixes after step 14 (2026-11-25; reports/fixes-after-step14-2026-11-25.md), beyond the rows above (8r: the
#     damping; 8w / 8y: --solver-fixes 0 is the solver before, to the bit; 8x / 8z: the benchmarks with the fixes on).
#     (a) the density correction on the particles only (Params::densityCorrectsPositions): the pipe scene's grid flux
#         within 1 % of Q (step 13's limit; 0.973 without it, 1.0000 with it), and without it outside 1 % (the defect).
#     (b) the viscosity-then-pressure splitting (Params::viscosityPressurePredictor + the reflection): row 8s's plate
#         flow at 0 deg run with the 20 ms step it could not pass (binned profile 2.3 % against the 2 % limit) passes
#         it now (1.0 %); with the predictor and the reflection off it fails again.
#     (c) a thin plate free in the stream at 2 mm / 20 ms (it blew up at the first step, step 13): 10 s, no particle
#         faster than 5 x the inlet speed, none through the plate.
#     (d) the CPU hashes of the solver as it is now (the channel with its plates and the slot, defaults), recorded
#         2026-11-25: a regression check of the CPU path of the fixes.
$C --scene pipe --backend gpu --tank 0.16,0.08,0.08 --cell-mm 2 --open-top 1 --sim-time 0.8 --emitter-speed 0.3 --density-moves-particles 1 > "$OUT/fix_pipe.log" 2>&1
fpq=$(num flux_over_q "$OUT/fix_pipe.log"); fpo=$(num flux_over_q "$OUT/scene_pipe.log")
S20="--scene slot --viscosity-x 100 --time 9 --fps 20 --slot-from 3 --slot-angle 0 --state 0 --pictures 0 --quiet 1"
$W $S20 --out "$OUT/fix_slot20" > "$OUT/fix_slot20.log" 2>&1
$W $S20 --param viscosityPressurePredictor=0 --param pressureReflection=0 --out "$OUT/fix_slot20_b" > "$OUT/fix_slot20_b.log" 2>&1
fsb=$(num bins_rms_over_mean "$OUT/fix_slot20.log"); fsx=$(num bins_rms_over_mean "$OUT/fix_slot20_b.log")
$W --scene plate --cyl-d-mm 26 --plate-angle 60 --plate-thick-mm 4 --time 10 --fps 10 --force-from 5 --state 0 --pictures 0 --quiet 1 --out "$OUT/fix_plate" > "$OUT/fix_plate.log" 2>&1
fpm=$(num max_speed_m_s "$OUT/fix_plate.log"); fpc=$(grep "^CHANNEL" "$OUT/fix_plate.log" | grep -o -E "crossings=[0-9]+" | cut -d= -f2)
H7=$($W --scene channel --inlet 1 --backend cpu --time 0.4 --fps 10 --hash 1 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_hash_ch14" 2>&1 | grep -E "^HASH" | cut -d" " -f2-3)
H8=$($W --scene slot --slot-angle 30 --backend cpu --viscosity-x 100 --time 1 --fps 10 --hash 1 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_hash_sl14" 2>&1 | grep -E "^HASH" | cut -d" " -f2-3)
# H7, H8 re-recorded 2026-12-04: the CPU's density-correction field no longer carries the inflow velocity on the inflow
# faces (review G, difference 8; row 8ov-h).  Were 7877e97b3814f741 / a5c8c7989dbff541 and 1a201c9f99359d20 / 28fe08fdb553d55b.
if awk -v q="${fpq:-0}" -v o="${fpo:-1}" -v b="${fsb:-1}" -v x="${fsx:-0}" -v m="${fpm:-9}" \
     'function ab(v) { return v < 0 ? -v : v } BEGIN{ exit !(ab(q - 1) <= 0.01 && ab(o - 1) > 0.01 && b <= 0.02 && x > 0.02 && m > 0 && m <= 0.1) }' \
   && [ "${fpc:-1}" = "0" ] && [ "$H7" = "particles=9a599c5d539d9580 grid=df170291e229d3ef" ] && [ "$H8" = "particles=4ff4205588afc46b grid=64a9af6baa1fd17e" ]; then
  row "fixes after step 14" PASS "pipe flux $fpq Q (without $fpo); plate flow 100 x water at 20 ms: bins $fsb (limit 0.02; predictor + reflection off $fsx); thin plate 10 s: fastest $fpm m/s (limit 0.1 = 5 x 2 cm/s), 0 through; CPU hashes as recorded"
else
  row "fixes after step 14" FAIL "pipe ${fpq:-?} (without ${fpo:-?}); slot 20 ms bins ${fsb:-?}, off ${fsx:-?}; plate fastest ${fpm:-?} through ${fpc:-?}; hashes ${H7:-?} / ${H8:-?} (fix_*.log, run_hash_*14)"
fi

# 8t. ground truth (plan step 15, 2026-11-26; reports/step15-ground-truth-2026-11-26.md): Water3DRun --truth writes per
#     frame the MAC face velocity as the projection left it, the cell-centred copy, the pressure in Pa, ink and particles
#     per cell, the cell flags (NumPy .npy), once the SDF / open fractions / solids, and run.json + frames.jsonl.  Short
#     runs, every output folder deleted here once read.  Every row has a deliberate error that must make it fail.
#     (a) bits: every array read back equals the solver's (or the buffer derived from it) bit for bit, card and CPU, the
#         small Taylor-Green box and the dataset channel (inlet, plates, ink); the compact particle file too
#         (truth_order: u written x slowest under a C-order header);
#     (b) frame times: frames.jsonl's times within 5e-9 s of k / fps (frame_late);
#     (c) the stored faces as divergence-free as the solve left them (the solver's own post-projection maximum, within
#         0.1 %; relative to U / dx at most 1e-3) and the flow through every x section of the channel within 0.1 % of
#         the SET rate, also read back by the standard-library Python reader (truth_stagger: u at the cell centres;
#         inlet_rate: the solver's inlet 10 % strong);
#     (d) the cell-centred copy equals the faces' float32 mean (truth_cc: one face);
#     (e) ink per cell: the total equals the particles', each port's streak centre per 20 mm slab within 0.5 mm of the
#         particles' (a quarter cell), the Python reader rebins the state file to the same ink and count in every cell
#         (truth_ink_cell: particles binned in tank instead of grid metres, 2 cells off);
#     (f) the pressure in Pa: water at rest in the channel with its plates dp/dy = rho g within 1e-3 (rms of the rest
#         under 1e-3 rho g H), the duct's gradient within 0.95-1.07 of the exact laminar one, as row 8y (truth_pressure_dt:
#         the field x dt_proj / dt, the reflection's 1 / (1 + r) taken for a pressure scale);
#     (g) run.json alone repeats the run (--rerun): CPU particle and grid hashes identical, the card within 3 x the
#         difference of two plain runs (floors 2e-4 velocity, 1e-3 pressure, under the card's known 0.1 % spread); a
#         run.json with the viscosity edited changes the run, one with the cell size edited is refused.
#     Off by default (no --truth): the solver's new switch (keepProjectedField) stays off, the CPU hash rows above
#     (8w, 8y, 8zz) are the check that nothing else changed.
TB="--pictures 0 --quiet 1 --truth-verify 1 --truth-check 1"
TCH="--scene channel --inlet 1 --ink 1 --start-flow 1"
$W --scene box --tg 16,0.03 --time 0.2 --fps 30 $TB --truth all --state-format both --out "$OUT/tr_box_g" > "$OUT/tr_box_g.log" 2>&1
$W --scene box --tg 16,0.03 --time 0.2 --fps 30 $TB --truth all --state-format both --backend cpu --out "$OUT/tr_box_c" > "$OUT/tr_box_c.log" 2>&1
$W $TCH --time 0.5 --fps 30 $TB --truth all --state-every 15 --out "$OUT/tr_ch_g" > "$OUT/tr_ch_g.log" 2>&1
$W $TCH --time 0.0667 --fps 30 $TB --truth all --state-every 2 --backend cpu --out "$OUT/tr_ch_c" > "$OUT/tr_ch_c.log" 2>&1
python3 tools/water3d_truth_read.py check "$OUT/tr_ch_g" 15 > "$OUT/tr_py_g.log" 2>&1
python3 tools/water3d_truth_read.py check "$OUT/tr_ch_c" 2 > "$OUT/tr_py_c.log" 2>&1
python3 tools/water3d_truth_read.py summary "$OUT/tr_ch_g" > "$OUT/tr_summary.log" 2>&1
jl_g=$(wc -l < "$OUT/tr_ch_g/truth/frames.jsonl" 2>/dev/null); jl_b=$(wc -l < "$OUT/tr_box_c/truth/frames.jsonl" 2>/dev/null)
rm -rf "$OUT/tr_box_g" "$OUT/tr_box_c" "$OUT/tr_ch_g" "$OUT/tr_ch_c"
$W --scene box --tg 16,0.03 --time 0.2 --fps 30 --state 0 $TB --truth all --break truth_order --out "$OUT/tr_b_order" > "$OUT/tr_b_order.log" 2>&1
$W --scene box --tg 16,0.03 --time 0.2 --fps 30 --state 0 $TB --truth params --break frame_late --out "$OUT/tr_b_late" > "$OUT/tr_b_late.log" 2>&1
$W --scene box --tg 16,0.03 --time 0.2 --fps 30 --state 0 $TB --truth all --break truth_cc --out "$OUT/tr_b_cc" > "$OUT/tr_b_cc.log" 2>&1
$W $TCH --time 0.2 --fps 30 --state 0 $TB --truth faces,flags --break truth_stagger --out "$OUT/tr_b_stag" > "$OUT/tr_b_stag.log" 2>&1
$W $TCH --time 0.2 --fps 30 --state 0 $TB --truth faces,flags --break inlet_rate --out "$OUT/tr_b_rate" > "$OUT/tr_b_rate.log" 2>&1
$W $TCH --time 0.2 --fps 30 --state-every 6 $TB --truth ink,params --break truth_ink_cell --out "$OUT/tr_b_ink" > "$OUT/tr_b_ink.log" 2>&1
python3 tools/water3d_truth_read.py check "$OUT/tr_b_ink" 6 > "$OUT/tr_py_b.log" 2>&1
rm -rf "$OUT"/tr_b_order "$OUT"/tr_b_late "$OUT"/tr_b_cc "$OUT"/tr_b_stag "$OUT"/tr_b_rate "$OUT"/tr_b_ink
tget() { grep -E "^$1 " "$3" | tail -1 | grep -o -E "(^| )$2=[^ ]+" | cut -d= -f2; }
# (a) bits
ta=""; tab=0
for r in tr_box_g tr_box_c tr_ch_g tr_ch_c; do
  vf=$(tget TRUTH verify_failed "$OUT/$r.log"); va=$(tget TRUTH verify_arrays "$OUT/$r.log"); fw=$(tget TRUTH frames_written "$OUT/$r.log")
  ta="$ta$r ${va:-?} arrays ${vf:-?} failed; "
  [ "${vf:-1}" = "0" ] && [ "${va:-0}" -gt 0 ] || tab=1
done
cf_g=$(tget COMPACT failed "$OUT/tr_box_g.log"); cf_c=$(tget COMPACT failed "$OUT/tr_box_c.log")
cpe=$(tget COMPACT pos_err_max_m "$OUT/tr_box_g.log"); cve=$(tget COMPACT vel_err_rel_max "$OUT/tr_box_g.log")
tbo=$(tget TRUTH verify_failed "$OUT/tr_b_order.log")
bpf=$(tget TRUTH bytes_per_frame "$OUT/tr_ch_g.log")
if [ "$tab" -eq 0 ] && [ "${cf_g:-1}" = "0" ] && [ "${cf_c:-1}" = "0" ] && [ "${tbo:-0}" -ge 1 ] && grep -q "arrays_ok=1" "$OUT/tr_py_g.log" && grep -q "complete: True" "$OUT/tr_summary.log"; then
  row "truth: files equal the solver (bits)" PASS "${ta}compact files identical (position error <= ${cpe:-?} m, velocity ${cve:-?} relative); channel ${bpf:-?} bytes per frame; truth_order: ${tbo} fail"
else
  row "truth: files equal the solver (bits)" FAIL "${ta}compact ${cf_g:-?}/${cf_c:-?}; truth_order ${tbo:-?} (tr_*.log)"
fi
# (b) frame times
te1=$(tget TRUTH_CHECK time_err_max_s "$OUT/tr_ch_g.log"); te2=$(tget TRUTH_CHECK time_err_max_s "$OUT/tr_box_c.log"); teb=$(tget TRUTH_CHECK time_err_max_s "$OUT/tr_b_late.log")
if awk -v a="${te1:-1}" -v b="${te2:-1}" -v c="${teb:-0}" 'BEGIN{exit !(a <= 5e-9 && b <= 5e-9 && c > 5e-9)}' && [ "${jl_g:-0}" = "16" ] && [ "${jl_b:-0}" = "7" ]; then
  row "truth: frame times exact" PASS "frames.jsonl: channel $te1 s, CPU box $te2 s (limit 5e-9 s), 16 and 7 records; frame_late: $teb s"
else
  row "truth: frame times exact" FAIL "channel ${te1:-?}, box ${te2:-?}, records ${jl_g:-?} ${jl_b:-?}; frame_late ${teb:-?} (tr_ch_g.log, tr_box_c.log, tr_b_late.log)"
fi
# (c) divergence-free, flux = set rate
tc=""; tcb=0
for r in tr_ch_g tr_ch_c tr_box_g tr_box_c; do
  d=$(tget TRUTH_CHECK div_max_1_s "$OUT/$r.log"); s=$(tget TRUTH_CHECK solver_post_div_max_1_s "$OUT/$r.log"); dr=$(tget TRUTH_CHECK div_rel_max "$OUT/$r.log")
  tc="$tc$r ${d:-?} (solver ${s:-?}, ${dr:-?} U/dx); "
  awk -v d="${d:-1}" -v s="${s:-0}" -v r="${dr:-1}" 'BEGIN{exit !(s > 0 && d <= 1.001 * s && r <= 1e-3)}' || tcb=1
done
fe1=$(tget TRUTH_CHECK flux_err_max "$OUT/tr_ch_g.log"); fn1=$(tget TRUTH_CHECK flux_frames "$OUT/tr_ch_g.log"); fe2=$(tget TRUTH_CHECK flux_err_max "$OUT/tr_ch_c.log")
pfl=$(tget TRUTH_PY flux_ratio_min "$OUT/tr_py_g.log"); pfh=$(tget TRUTH_PY flux_ratio_max "$OUT/tr_py_g.log"); pdv=$(tget TRUTH_PY div_max_1_s "$OUT/tr_py_g.log")
d1=$(tget TRUTH_CHECK div_max_1_s "$OUT/tr_ch_g.log")
sdr=$(tget TRUTH_CHECK div_rel_max "$OUT/tr_b_stag.log"); sfe=$(tget TRUTH_CHECK flux_err_max "$OUT/tr_b_rate.log")
if [ "$tcb" -eq 0 ] && awk -v a="${fe1:-1}" -v n="${fn1:-0}" -v b="${fe2:-1}" -v l="${pfl:-0}" -v h="${pfh:-9}" -v p="${pdv:-9}" -v d="${d1:-0}" -v s="${sdr:-0}" -v f="${sfe:-0}" \
     'BEGIN{exit !(a <= 1e-3 && n >= 14 && b <= 1e-3 && l >= 0.999 && h <= 1.001 && p <= 1.001 * d && s > 1e-3 && f > 1e-3)}'; then
  row "truth: velocity divergence-free, flux" PASS "${tc}flux through every section: card ${fe1} ($fn1 frames), CPU ${fe2} of the set rate (limit 1e-3); Python $pfl..$pfh, div $pdv; truth_stagger: $sdr U/dx; inlet_rate: $sfe"
else
  row "truth: velocity divergence-free, flux" FAIL "${tc}flux card ${fe1:-?} (${fn1:-?} frames), CPU ${fe2:-?}; Python ${pfl:-?}..${pfh:-?} div ${pdv:-?}; truth_stagger ${sdr:-?}, inlet_rate ${sfe:-?} (tr_*.log)"
fi
# (d) cell-centred copy
td=""; tdb=0
for r in tr_ch_g tr_ch_c tr_box_g tr_box_c; do
  m=$(tget TRUTH_CHECK cc_mismatch "$OUT/$r.log"); n=$(tget TRUTH_CHECK cc_compared "$OUT/$r.log"); td="$td$r ${m:-?} of ${n:-?}; "
  [ "${m:-1}" = "0" ] && [ "${n:-0}" -gt 0 ] || tdb=1
done
pcm=$(tget TRUTH_PY cc_mismatch "$OUT/tr_py_g.log"); bcm=$(tget TRUTH_CHECK cc_mismatch "$OUT/tr_b_cc.log")
if [ "$tdb" -eq 0 ] && [ "${pcm:-1}" = "0" ] && [ "${bcm:-0}" -gt 0 ]; then
  row "truth: cell centres match the faces" PASS "differing values: ${td}Python ${pcm}; truth_cc: $bcm"
else
  row "truth: cell centres match the faces" FAIL "${td}Python ${pcm:-?}; truth_cc ${bcm:-?} (tr_*.log)"
fi
# (e) ink per cell
it1=$(tget TRUTH_CHECK ink_total_rel_max "$OUT/tr_ch_g.log"); ic1=$(tget TRUTH_CHECK ink_centroid_max_mm "$OUT/tr_ch_g.log"); is1=$(tget TRUTH_CHECK ink_samples "$OUT/tr_ch_g.log")
it2=$(tget TRUTH_CHECK ink_total_rel_max "$OUT/tr_ch_c.log"); ic2=$(tget TRUTH_CHECK ink_centroid_max_mm "$OUT/tr_ch_c.log")
pim=$(tget TRUTH_PY ink_mismatch "$OUT/tr_py_g.log"); pnm=$(tget TRUTH_PY count_mismatch "$OUT/tr_py_g.log"); pic=$(tget TRUTH_PY ink_mismatch "$OUT/tr_py_c.log")
pit=$(tget TRUTH_PY ink_total_particles "$OUT/tr_py_g.log"); pct=$(tget TRUTH_PY ink_total_cells "$OUT/tr_py_g.log")
bic=$(tget TRUTH_CHECK ink_centroid_max_mm "$OUT/tr_b_ink.log"); bim=$(tget TRUTH_PY ink_mismatch "$OUT/tr_py_b.log")
if awk -v a="${it1:-1}" -v b="${ic1:-9}" -v n="${is1:-0}" -v c="${it2:-1}" -v d="${ic2:-9}" -v x="${bic:-0}" 'BEGIN{exit !(a <= 1e-6 && b <= 0.5 && n >= 20 && c <= 1e-6 && d <= 0.5 && x > 0.5)}' \
   && [ "${pim:-1}" = "0" ] && [ "${pnm:-1}" = "0" ] && [ "${pic:-1}" = "0" ] && [ -n "${pit:-}" ] && [ "$pit" = "${pct:-x}" ] && [ "${bim:-0}" -gt 0 ]; then
  row "truth: ink per cell matches particles" PASS "total within $it1 (card) $it2 (CPU), streak centres within $ic1 / $ic2 mm ($is1 slabs; limit 0.5 mm); Python rebinning: 0 cells differ, ink $pct = $pit; truth_ink_cell: $bic mm, $bim cells"
else
  row "truth: ink per cell matches particles" FAIL "total ${it1:-?}/${it2:-?}, centres ${ic1:-?}/${ic2:-?} mm (${is1:-?}); Python ink ${pim:-?} count ${pnm:-?} CPU ${pic:-?}, ${pct:-?} vs ${pit:-?}; truth_ink_cell ${bic:-?} mm ${bim:-?} (tr_*.log)"
fi
# (f) pressure: at rest, in the duct
$W --scene channel --time 1 --fps 10 --state 0 $TB --truth pressure,flags,params --truth-check-from 0.5 --rest-check 1 --check-from 0.5 --out "$OUT/tr_rest" > "$OUT/tr_rest.log" 2>&1
$W --scene channel --time 1 --fps 10 --state 0 $TB --truth pressure,flags,params --truth-check-from 0.5 --break truth_pressure_dt --out "$OUT/tr_rest_b" > "$OUT/tr_rest_b.log" 2>&1
$W --scene channel --plates 0 --inlet 1 --start-flow 1 --time 4 --fps 10 --state 0 $TB --truth pressure,flags,params --truth-check-from 1 --out "$OUT/tr_duct" > "$OUT/tr_duct.log" 2>&1
rm -rf "$OUT/tr_rest" "$OUT/tr_rest_b" "$OUT/tr_duct"
rsl=$(tget TRUTH_CHECK rest_slope_min "$OUT/tr_rest.log"); rsh=$(tget TRUTH_CHECK rest_slope_max "$OUT/tr_rest.log"); rrs=$(tget TRUTH_CHECK rest_resid_max "$OUT/tr_rest.log")
rnf=$(tget TRUTH_CHECK rest_frames "$OUT/tr_rest.log"); rbs=$(tget TRUTH_CHECK rest_slope_mean "$OUT/tr_rest_b.log")
dg=$(tget TRUTH_CHECK duct_G_over_exact "$OUT/tr_duct.log"); dnf=$(tget TRUTH_CHECK duct_frames "$OUT/tr_duct.log")
if awk -v l="${rsl:-0}" -v h="${rsh:-9}" -v r="${rrs:-1}" -v n="${rnf:-0}" -v b="${rbs:-1}" -v g="${dg:-0}" -v m="${dnf:-0}" \
     'BEGIN{exit !(l >= 0.999 && h <= 1.001 && r <= 1e-3 && n >= 5 && (b < 0.999 || b > 1.001) && g >= 0.95 && g <= 1.07 && m >= 25)}'; then
  row "truth: pressure at rest and in the duct" PASS "rest: dp/dy $rsl..$rsh x rho g, rest $rrs rho g H ($rnf frames); duct: G $dg of the exact laminar ($dnf frames); truth_pressure_dt: $rbs"
else
  row "truth: pressure at rest and in the duct" FAIL "rest ${rsl:-?}..${rsh:-?} rest ${rrs:-?} (${rnf:-?}); duct ${dg:-?} (${dnf:-?}); truth_pressure_dt ${rbs:-?} (tr_rest*.log, tr_duct.log)"
fi
# (g) run.json repeats the run
RA="--scene channel --inlet 1 --ink 1 --time 0.0667 --fps 30 --state 0 --pictures 0 --quiet 1 --hash 1 --truth params"
$W $RA --backend cpu --out "$OUT/tr_ra" > "$OUT/tr_ra.log" 2>&1
$W --rerun "$OUT/tr_ra/truth/run.json" --out "$OUT/tr_rc" > "$OUT/tr_rc.log" 2>&1
sed 's/"viscosity": 9.99999997e-07/"viscosity": 2e-06/' "$OUT/tr_ra/truth/run.json" > "$OUT/tr_visc.json"
sed 's/"dx_m": 0.00200000009/"dx_m": 0.003/' "$OUT/tr_ra/truth/run.json" > "$OUT/tr_dx.json"
$W --rerun "$OUT/tr_visc.json" --out "$OUT/tr_rx" > "$OUT/tr_rx.log" 2>&1
$W --rerun "$OUT/tr_dx.json" --out "$OUT/tr_ry" > "$OUT/tr_ry.log" 2>&1; ryrc=$?
hA=$(grep -E "^HASH" "$OUT/tr_ra.log" | cut -d" " -f2-3); hC=$(grep -E "^HASH" "$OUT/tr_rc.log" | cut -d" " -f2-3); hX=$(grep -E "^HASH" "$OUT/tr_rx.log" | cut -d" " -f2-3)
GA="--scene channel --inlet 1 --ink 1 --time 0.4 --fps 10 --state 0 --pictures 0 --quiet 1 --truth faces,pressure,params"
$W $GA --out "$OUT/tr_ga" > "$OUT/tr_ga.log" 2>&1
$W $GA --out "$OUT/tr_gb" > "$OUT/tr_gb.log" 2>&1
$W --rerun "$OUT/tr_ga/truth/run.json" --out "$OUT/tr_gc" > "$OUT/tr_gc.log" 2>&1
sed 's/"viscosity": 9.99999997e-07/"viscosity": 2e-06/' "$OUT/tr_ga/truth/run.json" > "$OUT/tr_gvisc.json"
$W --rerun "$OUT/tr_gvisc.json" --out "$OUT/tr_gx" > "$OUT/tr_gx.log" 2>&1
$W --truth-compare "$OUT/tr_ga,$OUT/tr_gb" > "$OUT/tr_cmp_ab.log" 2>&1
$W --truth-compare "$OUT/tr_ga,$OUT/tr_gc" > "$OUT/tr_cmp_ac.log" 2>&1
$W --truth-compare "$OUT/tr_ga,$OUT/tr_gx" > "$OUT/tr_cmp_ax.log" 2>&1
rm -rf "$OUT"/tr_ra "$OUT"/tr_rc "$OUT"/tr_rx "$OUT"/tr_ry "$OUT"/tr_ga "$OUT"/tr_gb "$OUT"/tr_gc "$OUT"/tr_gx
vab=$(tget TRUTH_COMPARE vel_rms_diff_over_rms_max "$OUT/tr_cmp_ab.log"); pab=$(tget TRUTH_COMPARE pressure_rms_diff_over_rms_max "$OUT/tr_cmp_ab.log")
vac=$(tget TRUTH_COMPARE vel_rms_diff_over_rms_max "$OUT/tr_cmp_ac.log"); pac=$(tget TRUTH_COMPARE pressure_rms_diff_over_rms_max "$OUT/tr_cmp_ac.log")
vax=$(tget TRUTH_COMPARE vel_rms_diff_over_rms_max "$OUT/tr_cmp_ax.log")
gcr=$(grep -c "^RERUN .*params_differing=0 params_missing=0 changed=- geometry=same" "$OUT/tr_gc.log")
if [ -n "$hA" ] && [ "$hA" = "$hC" ] && [ -n "$hX" ] && [ "$hX" != "$hA" ] && grep -q "changed=viscosity geometry=same" "$OUT/tr_rx.log" && [ "$ryrc" -ne 0 ] \
   && grep -q "differs from the file in grid" "$OUT/tr_ry.log" && [ "${gcr:-0}" = "1" ] \
   && awk -v ab="${vab:-1}" -v pab="${pab:-1}" -v ac="${vac:-1}" -v pac="${pac:-1}" -v ax="${vax:-0}" \
        'function mx(a, b) { return a > b ? a : b } BEGIN{ lv = mx(3 * ab, 2e-4); lp = mx(3 * pab, 1e-3); exit !(ab > 0 && ac <= lv && pac <= lp && ax > lv) }'; then
  row "truth: run.json reproduces the run" PASS "CPU: hashes identical ($hA); edited viscosity: differs; edited cell size: refused; card: rerun $vac / $pac (velocity / pressure, rms) against two plain runs $vab / $pab, edited viscosity $vax"
else
  row "truth: run.json reproduces the run" FAIL "CPU ${hA:-?} / ${hC:-?}, edited ${hX:-?}, dx rc ${ryrc}; card rerun ${vac:-?} / ${pac:-?} vs ${vab:-?} / ${pab:-?}, edited ${vax:-?} (tr_r*.log, tr_g*.log, tr_cmp_*.log)"
fi

# 8rig. the rig (2026-11-29, reports/rig-scene-2026-11-29.md): the user's CAD trough set up by the viewer's own code
#     (Water3DRun --scene rig = the start option SCENE=rig, Water3DSetup::seedRig): holes in the left wall, three vertical
#     plates on pins, an outlet wall with an 80 x 25 mm notch, a catch chamber behind it.
# 8rig-a. start empty (a free surface), four holes, 0.2 L/s, dye from every hole, 4 s (the water does not reach the notch yet):
#     the holes deliver the set rate x (t - ramp / 2) to a particle per hole (bookkeeping, as 8g; 1e-5 L), all of it is in
#     the tank (none lost by the solver; none in the chamber behind the wall), at most 200 particles deeper than 0.1 cell
#     inside a plate, pin or the wall (measured 41-46 in 4 s, 2026-11-29; corners and the pins' half cylinders, the resolution limit of step 7), the
#     jets land within 10 % of a ballistic throw (measured +1.4 %), the dye's tracers balance exactly and the share the free-surface
#     rule removes stays under 10 % (measured 5.5 %: the first layer on the dry floor is thinner than a cell).  rig_rate (the holes 10 % over the set rate) and no_push (particles not pushed
#     out of the solids, 597 measured inside) must fail it; dye_surface (the rule off) must leave at least 5 x more tracers in the air at
#     the end than the rule does (30,800 against 1,609 measured).
$W --scene rig --rig-mode empty --rig-inlet 4 --rig-lps 0.2 --time 4 --fps 10 --dye 1 --pictures 0 --quiet 1 --out "$OUT/rig_e" > "$OUT/rig_e.log" 2>&1
$W --scene rig --rig-mode empty --rig-inlet 4 --rig-lps 0.2 --time 4 --fps 10 --pictures 0 --quiet 1 --break rig_rate --out "$OUT/rig_eb" > "$OUT/rig_eb.log" 2>&1
$W --scene rig --rig-mode empty --rig-inlet 4 --rig-lps 0.2 --time 4 --fps 10 --pictures 0 --quiet 1 --break no_push --out "$OUT/rig_ep" > "$OUT/rig_ep.log" 2>&1
$W --scene rig --rig-mode empty --rig-inlet 4 --rig-lps 0.2 --time 4 --fps 10 --dye 1 --pictures 0 --quiet 1 --break dye_surface --out "$OUT/rig_ed" > "$OUT/rig_ed.log" 2>&1
rm -rf "$OUT/rig_e" "$OUT/rig_eb" "$OUT/rig_ep" "$OUT/rig_ed"
rd=$(tget RIG_FLOW delivered_L "$OUT/rig_e.log"); rl=$(tget RIG_FLOW lost_L "$OUT/rig_e.log"); rs=$(tget RIG_FLOW in_solids_max "$OUT/rig_e.log")
rc=$(tget RIG_FLOW chamber_before_overflow_L "$OUT/rig_e.log"); rj=$(tget RIG_JET jet_x_mm "$OUT/rig_e.log"); rb=$(tget RIG_JET ballistic_x_mm "$OUT/rig_e.log")
rbal=$(tget RIG_DYE balance "$OUT/rig_e.log"); rls=$(tget RIG_DYE lost_share "$OUT/rig_e.log"); ria=$(tget RIG_DYE in_air_at_end "$OUT/rig_e.log")
rbd=$(tget RIG_FLOW delivered_L "$OUT/rig_eb.log"); rps=$(tget RIG_FLOW in_solids_max "$OUT/rig_ep.log"); rda=$(tget RIG_DYE in_air_at_end "$OUT/rig_ed.log")
if awk -v d="${rd:-0}" -v l="${rl:-1}" -v s="${rs:-999999}" -v c="${rc:-1}" -v j="${rj:-0}" -v b="${rb:-0}" -v bal="${rbal:-1}" -v ls="${rls:-1}" \
       -v ia="${ria:-0}" -v bd="${rbd:-0}" -v ps="${rps:-0}" -v da="${rda:-0}" \
   'function ab(x) { return x < 0 ? -x : x } BEGIN{ a = 0.2 * (4 - 0.5);
      ok = ab(d - a) <= 1e-5 && ab(l) <= 1e-5 && s <= 200 && c == 0 && b > 0 && ab(j / b - 1) <= 0.10 && bal == 0 && ls <= 0.10;
      bad = ab(bd - a) > 0.01 && ps > 200 && da > 5 * (ia + 100);
      exit !(ok && bad) }'; then
  row "rig: start empty fills, nothing leaks" PASS "delivered $rd L (set x (t - ramp/2) 0.7), lost $rl, in solids at most $rs, chamber $rc; jets land at $rj mm (ballistic $rb); dye balance $rbal, removed $rls, in the air $ria; rig_rate $rbd L, no_push $rps in solids, dye_surface $rda in the air"
else
  row "rig: start empty fills, nothing leaks" FAIL "delivered ${rd:-?}, lost ${rl:-?}, solids ${rs:-?}, chamber ${rc:-?}, jet ${rj:-?}/${rb:-?}, dye ${rbal:-?} ${rls:-?} ${ria:-?}; rig_rate ${rbd:-?}, no_push ${rps:-?}, dye_surface ${rda:-?} (rig_e*.log)"
fi
# 8rig-b. start full (lid, full of water, out through the notch; the channel's full-box machinery), 0.2 L/s, dye, 6 s: the
#     water in the tank stays within 0.002 of the start (measured 1e-4), what came in left (out = delivered within 0.005 of the
#     delivered volume, measured 0.9995), at most 1000 particles inside a solid (measured 462; the whole box is water), the dye balances exactly with none removed (no
#     free-surface rule in a full box).
$W --scene rig --rig-mode full --rig-inlet 4 --rig-lps 0.2 --time 6 --fps 10 --dye 1 --pictures 0 --quiet 1 --out "$OUT/rig_f" > "$OUT/rig_f.log" 2>&1
rm -rf "$OUT/rig_f"
fd2=$(tget RIG_FLOW delivered_L "$OUT/rig_f.log"); fo2=$(tget RIG_FLOW out_L "$OUT/rig_f.log"); fs2=$(tget RIG_FLOW in_solids_max "$OUT/rig_f.log")
fv2=$(tget RIG_OUTFLOW inside_change "$OUT/rig_f.log"); fb2=$(tget RIG_DYE balance "$OUT/rig_f.log"); fl2=$(tget RIG_DYE lost "$OUT/rig_f.log")
if awk -v d="${fd2:-0}" -v o="${fo2:-0}" -v s="${fs2:-999999}" -v v="${fv2:-1}" -v b="${fb2:-1}" -v l="${fl2:-1}" \
   'function ab(x) { return x < 0 ? -x : x } BEGIN{ exit !(d > 0 && ab(o / d - 1) <= 0.005 && ab(v) <= 0.002 && s <= 1000 && b == 0 && l == 0) }'; then
  row "rig: start full, out = in, nothing leaks" PASS "delivered $fd2 L, out $fo2 L, tank volume change $fv2, in solids at most $fs2, dye balance $fb2 (none removed)"
else
  row "rig: start full, out = in, nothing leaks" FAIL "delivered ${fd2:-?}, out ${fo2:-?}, change ${fv2:-?}, solids ${fs2:-?}, dye ${fb2:-?} lost ${fl2:-?} (rig_f.log)"
fi

# 8ov. the simulator overhaul of 2026-12 (reports/sim-overhaul-2026-12/report.md on the project's notes machine): rows
#     for the defects of the rig bug scan of 2026-12-03 that had no test.
# 8ov-a. bad input is refused and a stopped run says so (tools/check_run_options.sh; the card is hidden, CPU only).
#     Before 2026-12-03, 37 of its first 40 cases ran to the end with exit 0 and a silently replaced value (a rate of 0
#     became 0.2 L/s, TWO_PHASE=0 switched two-phase on, an unknown option of another scene was ignored, a missing card
#     gave a CPU run without the card-only physics, a stalled run wrote "complete": true).
timeout -k 30 "$ROW_LIMIT" tools/check_run_options.sh build/Water3DRun > "$OUT/options.log" 2>&1
l=$(grep -E "^OPTIONS_RESULT" "$OUT/options.log" | tail -1)
if echo "$l" | grep -q " fail=0"; then row "run tool: bad input refused" PASS "$l"; else row "run tool: bad input refused" FAIL "${l:-no result} (options.log)"; fi
# 8ov-b. a non-finite value stops the run on the card (bug scan P2-N3: one NaN particle velocity made 79 % of the card's
#     field non-finite within a frame, the water stood still, exit 0).  Deliberate errors: a NaN particle velocity in the
#     filled rig, a NaN face in the full channel.  Each must end with exit 3 and a RUN_ERROR line naming non-finite values;
#     the rig run without the error exits 0.  (That a stopped run's record says "complete": false is a case of 8ov-a.)
NR="--scene rig --rig-mode filled --rig-lps 0.2 --solver-fixes 1 --surface-set 0 --set RIG_FRICTION=1 --time 0.2 --fps 30 --pictures 0 --quiet 1"   # --surface-set 0: as this row was measured (2026-12-04)
$W $NR --break nan_particle --out "$OUT/nan_rig" > "$OUT/nan_rig.log" 2>&1; n1=$?
$W --scene channel --inlet 1 --time 0.3 --fps 30 --pictures 0 --state 0 --quiet 1 --break nan_face --out "$OUT/nan_ch" > "$OUT/nan_ch.log" 2>&1; n2=$?
$W $NR --out "$OUT/nan_ok" > "$OUT/nan_ok.log" 2>&1; n3=$?
rm -rf "$OUT/nan_rig" "$OUT/nan_ch" "$OUT/nan_ok"
if [ $n1 -eq 3 ] && [ $n2 -eq 3 ] && [ $n3 -eq 0 ] && grep -q "^RUN_ERROR non-finite values" "$OUT/nan_rig.log" && grep -q "^RUN_ERROR non-finite values" "$OUT/nan_ch.log" \
   && ! grep -q "^RUN_ERROR" "$OUT/nan_ok.log"; then
  row "non-finite values stop the run" PASS "NaN particle (rig) and NaN face (channel): exit 3 with RUN_ERROR; the same rig run without the error: exit 0"
else
  row "non-finite values stop the run" FAIL "exits $n1 $n2 (want 3 3), clean run $n3 (want 0) (nan_rig.log, nan_ch.log, nan_ok.log)"
fi
# 8ov-c. the dye's own rules with prescribed velocities (build/Water3DDyeTest, CPU; the tool's header describes each test):
#     the slotted disk and the swirl, the divergence-free interpolation, and since 2026-12-03 the open ends (bug scan
#     P2-T1): tracers that reach the outlet's plane just over the floor in sinking water leave (4 of 4 within one step;
#     with the rule before, 2 of 4 stayed for ever: the dye values of 18-42 on the catch chamber's floor), and the closed
#     part of an inlet's wall keeps the tracers' density in a stagnation flow (physics 1; measured 0.995, chance +-0.024;
#     the rule before gave 1.32 with two thirds of the layer's tracers on the wall plane).  The tool checks that each old
#     rule still shows its defect, so these two tests can fail.
build/Water3DDyeTest > "$OUT/dyetest.log" 2>&1
l=$(grep -E "^DYE_TEST_RESULT" "$OUT/dyetest.log" | tail -1)
do=$(grep "^DYE_TEST_OUTLET rules=2026-12-03" "$OUT/dyetest.log" | grep -o "left_through_the_outlet=[0-9]*" | cut -d= -f2)
di=$(grep "^DYE_TEST_INLET_WALL rules=2026-12-03" "$OUT/dyetest.log" | grep -o "wall_layer_density=[0-9.]*" | cut -d= -f2)
if echo "$l" | grep -q "PASS"; then row "dye rules (known answers)" PASS "outlet: $do of 4 tracers left; inlet wall layer density $di (physics 1)"; else row "dye rules (known answers)" FAIL "${l:-no result}; outlet ${do:-?} of 4, wall density ${di:-?} (dyetest.log)"; fi

# 8ov-d. the speed kicks of the pressure reflection (bug scan P2-S5).  The rig started empty with the set of
#     the videos, 0.2 L/s, 2 mm, 4 s, twice.  Bound: sqrt(U_jet^2 + 2 g H) = 1.22 m/s (energy; H the holes' top edge);
#     an impact may throw a thin sheet somewhat faster than its own speed, so the limit is 1.15 x the bound.  RIG_SPEED
#     counts, for EVERY step, the fastest velocity a particle carries and the fastest velocity a particle was moved with.
#     The runs scatter (the card is not bit-reproducible and the events are rare), so three runs are summed.  Measured
#     2026-12-03/04, steps of about 2,430 with a particle CARRYING a velocity over 1.15 x the bound, per run: before 4-18
#     (mean 10.5 over 11 runs, single particles at 1.7-2.8 m/s), with the limit 0-3 (mean 0.7 over 10 runs; one earlier run
#     had 5, and 12 more runs of 2.2 s gave 0-3 and once 6); MOVED that fast: before mean 6, with the limit mean 1.8.
#     Judged: the three runs with the limit sum to at most 12 carried steps (expected about 3), the three runs of the set
#     before to at least 13 (expected about 30; so this row can fail), and the limit acts on under 1 % of the liquid cells
#     (measured 0.04 %).  What is left with the limit is one event in some runs, at 1.3 s: the floor sheet's first arrival
#     in the acute corner between plate B and the back glass, where water is thrown upward at 1.5-3 m/s (found with
#     --fast-diag 2026-12-04).  A converging corner can throw water faster than it arrives, so the energy bound is not a
#     law there; how much of it is the under-resolved corner is open (a grid-convergence check).  Cause and fix: the pressure
#     reflection handed the particles 0.9 x an IMPACT's pressure push, a rebound that then rang for tens of steps;
#     Params::pressureReflectionSmoothLimit hands on only a push that is smooth in time (a numerical device; an impact is
#     one plain projection, pressure-impulse theory).
#     The same runs give 8ov-g: the box walls' faces that lie inside SDF solids carry no flow (RIG_WALLFACES; physics 0).
RS="--scene rig --rig-mode empty --rig-lps 0.2 --solver-fixes 1 --surface-set 0 --set RIG_FRICTION=1 --film 1 --param filmEdgeBrake=1 --set RIG_CC=0.62 --time 4 --fps 10 --pictures 0 --quiet 1"   # --surface-set 0: as this row was measured (2026-12-04)
RSOLD="--param pressureReflectionSmoothLimit=0 --param isolatedDropsPinned=0 --param solidBoxFacesHeld=0"
for t in 1 2 3; do
  $W $RS --out "$OUT/spd_$t" > "$OUT/spd_$t.log" 2>&1
  $W $RS $RSOLD --out "$OUT/spdo_$t" > "$OUT/spdo_$t.log" 2>&1
  rm -rf "$OUT/spd_$t" "$OUT/spdo_$t"
done
sumkey() { local key=$1; shift; local s=0 v; for f in "$@"; do v=$(tget RIG_SPEED "$key" "$f"); [ -z "$v" ] && { echo ""; return; }; s=$((s + v)); done; echo $s; }
sc=$(sumkey steps_over_1.15_bound "$OUT"/spd_[123].log); sm=$(sumkey steps_move_over_1.15_bound "$OUT"/spd_[123].log)
so=$(sumkey steps_over_1.15_bound "$OUT"/spdo_[123].log); som=$(sumkey steps_move_over_1.15_bound "$OUT"/spdo_[123].log)
sf=$(for t in 1 2 3; do tget RIG_SPEED fastest_move_m_s "$OUT/spd_$t.log"; done | sort -g | tail -1)
sof=$(for t in 1 2 3; do tget RIG_SPEED fastest_particle_m_s "$OUT/spdo_$t.log"; done | sort -g | tail -1)
sl1=$(tget RIG_REFLECTION limited_share_of_liquid "$OUT/spd_1.log")
if awk -v a="${sc:-999}" -v l="${sl1:-1}" -v o="${so:-0}" 'BEGIN{ exit !(a <= 12 && l < 0.01 && o >= 13) }'; then
  row "rig: speed kicks of the reflection" PASS "three runs, steps over 1.15 x 1.22 m/s: carried $sc (limit 12), moved $sm, fastest move $sf m/s; limit on $sl1 of the liquid cells; set before: carried $so (13 or more), moved $som, up to $sof m/s"
else
  row "rig: speed kicks of the reflection" FAIL "three runs: carried ${sc:-?} (limit 12), moved ${sm:-?}, limited share ${sl1:-?}; set before ${so:-?} (want 13 or more) (spd_*.log, spdo_*.log)"
fi
# 8ov-g. (review E3) from the runs above: the largest velocity through a floor or glass face that lies inside an SDF solid
#     (plate feet, pins, the outlet wall).  Physics: 0.  Before, such faces were never held (measured 0.03 m/s with
#     no-slip solids, 0.18-0.24 with free-slip ones).
wf() { grep -E "^RIG_WALLFACES " "$1" | tail -1 | grep -o -E "largest_through_m_s=[0-9.eE+-]+" | cut -d= -f2 | sort -g | tail -1; }
wn=$(for t in 1 2 3; do wf "$OUT/spd_$t.log"; done | sort -g | tail -1); wo=$(for t in 1 2 3; do wf "$OUT/spdo_$t.log"; done | sort -g | tail -1)
if awk -v n="${wn:-9}" -v o="${wo:-0}" 'BEGIN{ exit !(n == 0 && o > 0.001) }'; then
  row "rig: walls under solids carry no flow" PASS "largest velocity through such faces $wn m/s (physics 0); before: $wo m/s"
else
  row "rig: walls under solids carry no flow" FAIL "now ${wn:-?} (want 0), before ${wo:-?} (want over 0.001) (spd_*.log, spdo_*.log)"
fi
# 8ov-h. (review G, difference 8; CPU) the first cell layer behind the channel's inlet keeps its water.  Before 2026-12-04
#     the CPU's density correction carried the inflow velocity on the inflow faces and moved every particle within a
#     cell of the inlet one extra inflow step per step: the layer held 0.67 of its particles (the card never did this).
#     A 4 mm channel, 3 s, both runs side by side on the CPU (about 2 minutes); --break corr_inflow is the old rule.
IL="--scene channel --inlet 1 --set CELL_MM=4 --backend cpu --time 3 --fps 10 --pictures 0 --state 0"
( CUDA_VISIBLE_DEVICES= SMOKE_MAX_WORKERS=8 $W $IL --out "$OUT/inl_a" > "$OUT/inl_a.log" 2>&1 ) &
( CUDA_VISIBLE_DEVICES= SMOKE_MAX_WORKERS=8 $W $IL --break corr_inflow --out "$OUT/inl_b" > "$OUT/inl_b.log" 2>&1 ) &
wait
rm -rf "$OUT/inl_a" "$OUT/inl_b"
ia=$(tget FLOW_INLET_LAYER fill "$OUT/inl_a.log"); ib=$(tget FLOW_INLET_LAYER fill "$OUT/inl_b.log")
if awk -v a="${ia:-0}" -v b="${ib:-9}" 'BEGIN{ exit !(a >= 0.93 && a <= 1.07 && b <= 0.80) }'; then
  row "CPU: inlet layer keeps its water" PASS "first cell layer behind the inlet $ia of its particles (0.93-1.07); old correction field: $ib"
else
  row "CPU: inlet layer keeps its water" FAIL "fill ${ia:-?} (want 0.93-1.07), old rule ${ib:-?} (want 0.80 or less) (inl_*.log)"
fi
# 8ov-i. the pool-surface set of the free-surface recipe (2026-12-04, the user's decision; bug scan IZ1): with the solver
#     fixes at a free surface the top 8.5 mm run without transfer compensation and surface tension acts, unless
#     --surface-set says otherwise; --surface-set 0 is the set before.  A 2 s fill each way: the record names the set,
#     no water is lost, no solve hits its cap, and no step moves water over 1.15 x the energy bound more than twice.
#     Surface tension's step factor (2026-12-04, the user's decision): not given it is 0.94 at 2 mm and the run takes
#     within 0.7-1.3 x the steps of the set before; --surface-step 0.235 is the factor before and takes over 1.8 x.
PS="--scene rig --rig-mode empty --rig-lps 0.2 --solver-fixes 1 --set RIG_FRICTION=1 --film 1 --param filmEdgeBrake=1 --set RIG_CC=0.62 --time 2 --fps 10 --pictures 0 --quiet 1"
$W $PS --out "$OUT/pool_a" > "$OUT/pool_a.log" 2>&1; pa=$?
$W $PS --surface-set 0 --out "$OUT/pool_b" > "$OUT/pool_b.log" 2>&1; pb=$?
$W $PS --surface-step 0.235 --out "$OUT/pool_c" > "$OUT/pool_c.log" 2>&1; pc=$?
rm -rf "$OUT/pool_a" "$OUT/pool_b" "$OUT/pool_c"
pfa=$(tget RIG_SURFACE_SET step_factor "$OUT/pool_a.log"); pfc=$(tget RIG_SURFACE_SET step_factor "$OUT/pool_c.log")
pnc=$(tget RIG_SPEED steps "$OUT/pool_c.log")
psa=$(tget RIG_SURFACE_SET set "$OUT/pool_a.log"); psb=$(tget RIG_SURFACE_SET set "$OUT/pool_b.log")
pna=$(tget RIG_SPEED steps "$OUT/pool_a.log"); pnb=$(tget RIG_SPEED steps "$OUT/pool_b.log")
pla=$(tget RIG_FLOW lost_share "$OUT/pool_a.log"); pca=$(tget RIG_SOLVE cap_hits "$OUT/pool_a.log"); pma=$(tget RIG_SPEED steps_move_over_1.15_bound "$OUT/pool_a.log")
if [ $pa -eq 0 ] && [ $pb -eq 0 ] && [ $pc -eq 0 ] && [ "$psa" = 2 ] && [ "$psb" = 0 ] && [ "${pca:-1}" = 0 ] && [ "$pfa" = 0.94 ] && [ "$pfc" = 0.235 ] \
   && awk -v a="${pna:-0}" -v b="${pnb:-1}" -v c="${pnc:-0}" -v l="${pla:-1}" -v m="${pma:-9}" 'BEGIN{ exit !(a < 1.3 * b && a > 0.7 * b && c > 1.8 * b && l < 1e-6 && l > -1e-6 && m <= 2) }'; then
  row "rig: pool-surface set of the recipe" PASS "default: set $psa (band + surface tension), step factor $pfa, $pna steps, lost share $pla, $pma steps over 1.15 x the bound; --surface-step 0.235: $pnc steps; --surface-set 0: set $psb, $pnb steps"
else
  row "rig: pool-surface set of the recipe" FAIL "exit $pa / $pb / $pc; set ${psa:-?} (want 2) / ${psb:-?} (want 0); step factor ${pfa:-?} (want 0.94) / ${pfc:-?} (want 0.235); steps ${pna:-?} / ${pnb:-?} / ${pnc:-?}; lost ${pla:-?}; cap hits ${pca:-?}; over 1.15 x ${pma:-?} (pool_*.log)"
fi
# 8ov-e. a lone drop on a surface (bug scan S2).  One particle (1 mm^3 of water) put 0.3 mm over the dry floor at 0.5 m/s
#     along it, 0.3 s: held by its contact line it must be at rest at the end (model: sigma w (cos theta_R - cos theta_A)
#     / m = 23 m/s^2 with the assumed angles 10 and 30 degrees, so it stops within about 22 ms); with the rule off it
#     still slides at 0.5 m/s (the defect).  A particle falling freely for 0.1 s must have g t = 0.98 m/s with the rule on
#     (it must not brake a drop that touches nothing).
TS="--scene rig --rig-mode empty --rig-no-inflow 1 --solver-fixes 1 --surface-set 0 --set RIG_FRICTION=1 --film 1 --param filmEdgeBrake=1 --fps 30 --pictures 0 --quiet 1"   # --surface-set 0: as this row was measured (2026-12-04)
$W $TS --time 0.3 --test-particle 250,0.3,50,0.5,0,0 --out "$OUT/drop_a" > "$OUT/drop_a.log" 2>&1
$W $TS --time 0.3 --test-particle 250,0.3,50,0.5,0,0 --param isolatedDropsPinned=0 --out "$OUT/drop_b" > "$OUT/drop_b.log" 2>&1
$W $TS --time 0.1 --test-particle 250,90,50,0,0,0 --out "$OUT/drop_c" > "$OUT/drop_c.log" 2>&1
rm -rf "$OUT/drop_a" "$OUT/drop_b" "$OUT/drop_c"
da=$(tget RIG_SPEED fastest_in_last_step_m_s "$OUT/drop_a.log"); db=$(tget RIG_SPEED fastest_in_last_step_m_s "$OUT/drop_b.log"); dc=$(tget RIG_SPEED fastest_in_last_step_m_s "$OUT/drop_c.log")
if awk -v a="${da:-9}" -v b="${db:-0}" -v c="${dc:-0}" 'BEGIN{ d = c - 0.98; if (d < 0) d = -d; exit !(a <= 0.001 && b >= 0.45 && d <= 0.01) }'; then
  row "lone drop held by its contact line" PASS "on the floor at 0.5 m/s: $da m/s after 0.3 s (rule off: $db); free fall 0.1 s: $dc m/s (g t = 0.98)"
else
  row "lone drop held by its contact line" FAIL "floor ${da:-?} (want 0), rule off ${db:-?} (want 0.5), free fall ${dc:-?} (want 0.98) (drop_*.log)"
fi
# 8ov-f. a filled start with the flow straightener is at rest (bug scan S3).  The straightener stands in the trough before
#     the water is put in; holes closed, 2 s: the particles' rms speed stays under 2 mm/s (measured 1.2: the trickle of
#     the top millimetre over the sill).  Built after the water, as before (the test switch RIG_STRAIGHTENER_LATE=1),
#     about 31 mL is pushed aside at the first step and the rms speed reaches 7 mm/s: must be over 4.
FS="--scene rig --rig-mode filled --rig-straightener 1 --rig-no-inflow 1 --solver-fixes 1 --surface-set 0 --set RIG_FRICTION=1 --time 2 --fps 10 --pictures 0 --quiet 1"   # --surface-set 0: as this row was measured (2026-12-04)
$W $FS --out "$OUT/strt_a" > "$OUT/strt_a.log" 2>&1
$W $FS --set RIG_STRAIGHTENER_LATE=1 --out "$OUT/strt_b" > "$OUT/strt_b.log" 2>&1
rm -rf "$OUT/strt_a" "$OUT/strt_b"
fa=$(tget RIG_STABLE rms_max_m_s "$OUT/strt_a.log"); fb=$(tget RIG_STABLE rms_max_m_s "$OUT/strt_b.log")
if awk -v a="${fa:-9}" -v b="${fb:-0}" 'BEGIN{ exit !(a <= 0.002 && b >= 0.004) }'; then
  row "rig: filled start with straightener rests" PASS "rms speed at most $fa m/s (limit 0.002); straightener added after the water: $fb"
else
  row "rig: filled start with straightener rests" FAIL "rms ${fa:-?} (limit 0.002), late ${fb:-?} (want 0.004 or more) (strt_*.log)"
fi

# 9 and 10 need a desktop session
export DISPLAY=${DISPLAY:-:0}
if [ -z "${XAUTHORITY:-}" ]; then XA=$(ls /run/user/"$(id -u)"/.mutter-Xwaylandauth.* 2>/dev/null | head -1); [ -n "$XA" ] && export XAUTHORITY=$XA; fi
if [ "$VIEWER" -eq 0 ]; then
  row "viewer self-test" SKIP "--no-viewer"; row "baked tap pour" SKIP "--no-viewer"; row "run and viewer bake agree" SKIP "--no-viewer"
elif [ -z "${XAUTHORITY:-}" ]; then
  row "viewer self-test" SKIP "no desktop session (log in at the machine)"; row "baked tap pour" SKIP "no desktop session"; row "run and viewer bake agree" SKIP "no desktop session"
else
  ( cd build && VIZIOR_VSYNC=0 VIZIOR_UI_SELFTEST=1 VIZIOR_LAYOUT_INI="$OUT/layout1.ini" timeout -k 5 300 ./SmokeEngine > "$OUT/viewer_selftest.log" 2>&1 )
  l=$(grep "summary:" "$OUT/viewer_selftest.log" | tail -1 | sed 's/.*summary: //')
  if echo "$l" | grep -q " 0 failed"; then row "viewer self-test" PASS "$l"; else row "viewer self-test" FAIL "${l:-no summary} (viewer_selftest.log)"; fi

  mkdir -p "$OUT/bake"
  ( cd build && VIZIOR_START_WORKSPACE=water3d VIZIOR_PLAY=1 VIZIOR_VSYNC=0 VIZIOR_LAYOUT_INI="$OUT/layout2.ini" \
      VIZIOR_WATER3D_TANK=0.1,0.1,0.1 VIZIOR_WATER3D_CELL_MM=2 VIZIOR_WATER3D_EMITTER=liquid \
      VIZIOR_WATER3D_EMITTER_MM=8 VIZIOR_WATER3D_EMITTER_LPS=0.05 VIZIOR_BAKE_FRAMES=10 VIZIOR_BAKE_DIR="$OUT/bake" \
      timeout -k 5 150 ./SmokeEngine > "$OUT/bake.log" 2>&1 ) &
  bp=$!
  for i in $(seq 1 140); do
    f=$(ls "$OUT/bake/frames" 2>/dev/null | wc -l)
    if [ "$f" -ge 10 ] && [ -f "$OUT/bake/units.txt" ] && grep -q "Nozzle delivered" "$OUT/bake/job.txt" 2>/dev/null; then sleep 2; break; fi
    sleep 1
  done
  pkill -P $bp timeout 2>/dev/null; wait $bp 2>/dev/null
  f=$(ls "$OUT/bake/frames" 2>/dev/null | wc -l)
  l=$(grep "Nozzle delivered" "$OUT/bake/job.txt" 2>/dev/null | tail -1)
  bd=$(echo "$l" | grep -o -E "[0-9.]+ of [0-9.]+" | awk '{print $1}'); bq=$(echo "$l" | grep -o -E "[0-9.]+ of [0-9.]+" | awk '{print $3}')
  bw=$(grep -c "WARNING" "$OUT/bake/job.txt" 2>/dev/null)
  if [ "$f" -eq 10 ] && [ -n "${bd:-}" ] && awk -v a="$bd" -v b="$bq" 'BEGIN{exit !(b > 0 && a / b > 0.999 && a / b < 1.001)}' && [ "${bw:-1}" -eq 0 ] \
     && grep -q "Mode: the workspace as set up" "$OUT/bake/job.txt"; then
    row "baked tap pour" PASS "10 frames, delivered $bd of $bq L, no step warning"
  else
    row "baked tap pour" FAIL "frames=$f, '${l:-no nozzle line}', warnings=${bw:-?} (bake.log, bake/job.txt)"
  fi

  # 10b. the command-line run and the viewer's bake of the same tap pour (10 frames, 30 fps) agree.  Graphics card:
  #      delivered volume exactly, rms speed and liquid particles (the solver removes a few, a chaotic count) within 3 x
  #      the range of three command-line runs (at least 0.3 %, about 4 sd of 8 runs measured on 2026-11-22), every
  #      frame.  Both take frame k at exactly k / 30 s (since 2026-11-23 the bake reads its float setting 33.333332 ms
  #      as 1 / 30 s, Water3DSetup::frameIntervalFromMs; before it sat 1.2 ns a frame early).  CPU (bit-repeatable): a CPU bake and a CPU
  #      command-line run write the same 10 frame lines to every digit.  setup (flow rate +10 %, a mis-copied
  #      constant) must fail.
  for i in 1 2 3; do
    $W --scene tap10 --time 0.3 --fps 30 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_vs_bake_$i" > "$OUT/run_vs_bake_$i.log" 2>&1
  done
  $W --scene tap10 --time 0.3 --fps 30 --state 0 --pictures 0 --quiet 1 --break setup --out "$OUT/run_vs_bake_break" > "$OUT/run_vs_bake_break.log" 2>&1
  bake_cmp() {   # $1 = bake frames.txt, rest = command-line frames.txt; prints the worst rms difference / allowed, "BAD" when over
    awk 'FNR == 1 { fi++ } /^#/ { next }
      fi == 1 { bv[$1, 1] = $9; bv[$1, 2] = $6; bd[$1] = $11; nb[$1] = 1; next }
      { k = $1; nn[k]++; if ($11 != bd[k]) bad = 1
        for (q = 1; q <= 2; q++) { v = (q == 1) ? $9 : $6; s[k, q] += v; if (nn[k] == 1 || v < lo[k, q]) lo[k, q] = v; if (nn[k] == 1 || v > hi[k, q]) hi[k, q] = v } }
      END { worst = 0; nf = 0; for (k in nb) { if (!(k in nn)) { bad = 1; continue } nf++
              for (q = 1; q <= 2; q++) { m = s[k, q] / nn[k]; d = bv[k, q] - m; if (d < 0) d = -d;
                a = 3 * (hi[k, q] - lo[k, q]); if (a < 0.003 * m) a = 0.003 * m; if (a > 0 && d / a > worst) worst = d / a; if (d > a) bad = 1 } }
            if (nf != 10) bad = 1; printf "%d frames, delivered equal, rms speed and particles within %.2f of allowed%s", nf, worst, bad ? " BAD" : "" }' "$@"
  }
  if [ -f "$OUT/bake/frames.txt" ]; then
    vc=$(bake_cmp "$OUT/bake/frames.txt" "$OUT"/run_vs_bake_[123]/frames.txt)
    vcb=$(bake_cmp "$OUT/bake/frames.txt" "$OUT/run_vs_bake_break/frames.txt")
  fi
  # the CPU run first, then the CPU bake (a viewer next to a 20-thread CPU job exits early)
  $W --scene tap10 --time 0.3 --fps 30 --backend cpu --state 0 --pictures 0 --quiet 1 --out "$OUT/run_vs_bake_cpu" > "$OUT/run_vs_bake_cpu.log" 2>&1
  mkdir -p "$OUT/bake_cpu"
  ( cd build && VIZIOR_START_WORKSPACE=water3d VIZIOR_PLAY=0 VIZIOR_VSYNC=0 VIZIOR_LAYOUT_INI="$OUT/layout3.ini" VIZIOR_WATER3D_BACKEND=cpu \
      VIZIOR_WATER3D_TANK=0.1,0.1,0.1 VIZIOR_WATER3D_CELL_MM=2 VIZIOR_WATER3D_EMITTER=liquid \
      VIZIOR_WATER3D_EMITTER_MM=8 VIZIOR_WATER3D_EMITTER_LPS=0.05 VIZIOR_BAKE_FRAMES=10 VIZIOR_BAKE_DIR="$OUT/bake_cpu" \
      timeout -k 5 240 ./SmokeEngine > "$OUT/bake_cpu.log" 2>&1 ) &
  bp=$!
  for i in $(seq 1 230); do
    grep -q "Nozzle delivered" "$OUT/bake_cpu/job.txt" 2>/dev/null && break
    sleep 1
  done
  pkill -P $bp timeout 2>/dev/null; wait $bp 2>/dev/null
  cd1=$(grep -v "^#" "$OUT/bake_cpu/frames.txt" 2>/dev/null | wc -l)
  cdiff=$(diff <(grep -v "^#" "$OUT/bake_cpu/frames.txt" 2>/dev/null) <(grep -v "^#" "$OUT/run_vs_bake_cpu/frames.txt" | cut -d" " -f1-12) | grep -c "^>")
  if echo "${vc:-BAD}" | grep -q -v BAD && echo "${vcb:-}" | grep -q BAD && [ "$cd1" = "10" ] && [ "$cdiff" = "0" ]; then
    row "run and viewer bake agree" PASS "graphics card: $vc; CPU: 10 of 10 frame lines identical; setup: BAD"
  else
    row "run and viewer bake agree" FAIL "card: ${vc:-no bake frames}; CPU bake lines $cd1, differing $cdiff; setup: ${vcb:-?} (run_vs_bake_*, bake_cpu)"
  fi
fi

if [ "$FULL" -eq 1 ]; then
  $B --emitter-test --backend cpu > "$OUT/emitter_cpu.log" 2>&1
  l=$(grep -E "^emitter_test" "$OUT/emitter_cpu.log" | tail -1)
  if echo "$l" | grep -q " failed=0 "; then row "nozzle tests (CPU)" PASS "$l"; else row "nozzle tests (CPU)" FAIL "${l:-no result} (emitter_cpu.log)"; fi
  $B --solid-test --backend cpu > "$OUT/solid_cpu.log" 2>&1
  l=$(grep -E "^solid_test" "$OUT/solid_cpu.log" | tail -1)
  if echo "$l" | grep -q " failed=0 "; then row "solid tests (CPU)" PASS "$l"; else row "solid tests (CPU)" FAIL "${l:-no result} (solid_cpu.log)"; fi
  $B --thin-test --backend cpu > "$OUT/thin_cpu.log" 2>&1
  l=$(grep -E "^thin_test" "$OUT/thin_cpu.log" | tail -1)
  if echo "$l" | grep -q " failed=0 "; then row "thin layers (CPU)" PASS "$l"; else row "thin layers (CPU)" FAIL "${l:-no result} (thin_cpu.log)"; fi
  # CPU against GPU: the film's acceleration and the glass's column height agree
  cg=$(for id in S7_film_incline_accel_S1.000 S3_rest_glass_height S3_rest_glass_height_two_phase; do
         a=$(grep -o -E "id=${id}_gpu measured=[0-9.eE+-]+" "$OUT/solid_gpu.log" | cut -d= -f3)
         b=$(grep -o -E "id=${id}_cpu measured=[0-9.eE+-]+" "$OUT/solid_cpu.log" | cut -d= -f3)
         awk -v a="${a:-0}" -v b="${b:-1}" -v n="$id" 'BEGIN{d = (a - b) / b; if (d < 0) d = -d; printf "%s %.2g ", n, d; exit !(d < 2e-3)}' || echo BAD
       done)
  if echo "$cg" | grep -q BAD; then row "solids, CPU against GPU" FAIL "$cg (relative differences, limit 0.2 %)"; else row "solids, CPU against GPU" PASS "$cg"; fi
  $B --quick --box-size 0.1 > "$OUT/quick01.log" 2>&1
  l=$(grep -E "^rows=" "$OUT/quick01.log" | tail -1); p=$(echo "$l" | grep -o -E "pass=[0-9]+" | cut -d= -f2)
  if [ -n "${p:-}" ] && [ "$p" -ge 27 ]; then row "quick scorecard, 0.1 m box" PASS "$l"; else row "quick scorecard, 0.1 m box" FAIL "${l:-no result} (quick01.log)"; fi
  $B > "$OUT/full.log" 2>&1; rc=$?
  p=$(grep -c "^BENCH .*status=PASS" "$OUT/full.log"); n=$(grep -c "^BENCH " "$OUT/full.log")
  if [ $rc -ne 2 ] && [ "$n" -eq 148 ] && [ "$p" -ge 106 ]; then row "full scorecard" PASS "$p of $n pass (expected 107-109)"; else row "full scorecard" FAIL "$p of $n pass, exit $rc (full.log; exit 2 = card memory short, run alone)"; fi
fi

echo
if [ "$FAILS" -eq 0 ]; then
  echo "RESULT: all checks passed ($SKIPS skipped)"
  tl=$(cat "$OUT"/*.log 2>/dev/null | grep -a -c "^ROW_TIMEOUT"); [ "${tl:-0}" -gt 0 ] && echo "NOTE: $tl tool call(s) hit the time limit of $ROW_LIMIT s (grep ROW_TIMEOUT in $OUT)"
  [ "$KEEP" -eq 0 ] && [ "$SKIPS" -eq 0 ] && rm -rf "$OUT"
  exit 0
fi
tl=$(cat "$OUT"/*.log 2>/dev/null | grep -a -c "^ROW_TIMEOUT"); [ "${tl:-0}" -gt 0 ] && echo "NOTE: $tl tool call(s) hit the time limit of $ROW_LIMIT s (grep ROW_TIMEOUT in $OUT)"
echo "RESULT: $FAILS check(s) FAILED, logs kept in $OUT"
exit 1
