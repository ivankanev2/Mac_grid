#!/bin/bash
# check_all.sh: one command that runs every check of the 3D water solver and the viewer
# and prints PASS / FAIL per check.  Run it before and after every change (plan rows 5+):
# a check that passed before and fails after is a regression of that change.
#
#   tools/check_all.sh                  about 10 minutes, needs the graphics card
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
B=build/Water3DBenchmark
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
W=build/Water3DRun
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
  row "run: state files read back" PASS "10 of 10 identical, last $cnt particles, mean $bpf bytes per frame (128 + 24 per particle); state_io: $sxb fail"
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

# 8e. the channel of step 6 (300 x 100 x 100 mm, 2 mm cells, three slanted full-depth plates 4 cells thick), closed and
#     completely full of water, at rest for 3 s: rms speed under 0.1 mm/s and no particle faster than 1 mm/s (physics
#     says 0; 10 s measured 2026-11-22: rms 4 um/s, fastest 0.12 mm/s), no particle inside a plate (deeper than 0.1
#     cell), none through a plate (every particle followed), particle count constant.  no_extend (empty cut cells as
#     zero-pressure holes) must fail it.  INFO, not judged: 1 s with an eddy of 5.5 cm/s (particles that sit within
#     0.3 cell of the square plate tips, outside the plate as the solver's grid SDF sees it; fast particles at the walls)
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
  #      frame.  The command-line runs take --frame-ms 33.333333 because the bake holds its frame interval as float
  #      milliseconds (frame k at k x 33.333332 ms, 1.2 ns a frame short of k / 30 s).  CPU (bit-repeatable): a CPU bake and a CPU
  #      command-line run write the same 10 frame lines to every digit.  setup (flow rate +10 %, a mis-copied
  #      constant) must fail.
  for i in 1 2 3; do
    $W --scene tap10 --time 0.3 --frame-ms 33.333333 --state 0 --pictures 0 --quiet 1 --out "$OUT/run_vs_bake_$i" > "$OUT/run_vs_bake_$i.log" 2>&1
  done
  $W --scene tap10 --time 0.3 --frame-ms 33.333333 --state 0 --pictures 0 --quiet 1 --break setup --out "$OUT/run_vs_bake_break" > "$OUT/run_vs_bake_break.log" 2>&1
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
  $W --scene tap10 --time 0.3 --frame-ms 33.333333 --backend cpu --state 0 --pictures 0 --quiet 1 --out "$OUT/run_vs_bake_cpu" > "$OUT/run_vs_bake_cpu.log" 2>&1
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
  [ "$KEEP" -eq 0 ] && [ "$SKIPS" -eq 0 ] && rm -rf "$OUT"
  exit 0
fi
echo "RESULT: $FAILS check(s) FAILED, logs kept in $OUT"
exit 1
