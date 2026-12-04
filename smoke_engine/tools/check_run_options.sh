#!/bin/bash
# check_run_options.sh: Water3DRun fails loudly on bad input (2026-12-03, bug scan P2-O1, P2-O2, P2-O3, P2-B1, P2-N3, P2-R1).
# Every case is a set-up that must be REFUSED with the stated exit code and a message, or a short CPU run whose
# record must say what happened.  No graphics card is used (the card is hidden), so this can run beside a card job.
#
#   tools/check_run_options.sh [path/to/Water3DRun]      prints one line per case and "OPTIONS_RESULT pass=N fail=M"
#
# Before these fixes each of the refused cases ran with exit 0 and a silently replaced value.
cd "$(dirname "$0")/.." || exit 2
W=${1:-build/Water3DRun}
OUT=$(mktemp -d /tmp/water3d-options.XXXXXX)
export CUDA_VISIBLE_DEVICES=
export SMOKE_MAX_WORKERS=${SMOKE_MAX_WORKERS:-4}
PASS=0; FAIL=0
# refuse NAME EXIT "message part" args...
refuse() {
  local name=$1 want=$2 msg=$3; shift 3
  "$W" "$@" --out "$OUT/x" > "$OUT/log" 2>&1 < /dev/null; local rc=$?
  if [ $rc -eq "$want" ] && grep -q -- "$msg" "$OUT/log"; then PASS=$((PASS + 1)); printf "PASS  %-34s exit %d, \"%s\"\n" "$name" $rc "$msg"
  else FAIL=$((FAIL + 1)); printf "FAIL  %-34s exit %d (want %d), message wanted \"%s\"; got: %s\n" "$name" $rc "$want" "$msg" "$(tail -1 "$OUT/log" | cut -c1-140)"; fi
}
R="--scene rig --backend cpu --time 0.05 --fps 30 --pictures 0"
# ---- values the rig cannot build (were clamped or replaced)
refuse "rate above the range"        2 "RIG_LPS=5"            $R --rig-lps 5
refuse "negative rate"               2 "RIG_LPS=-0.1"         $R --rig-lps -0.1
refuse "inlet plate that is not one" 2 "RIG_INLET=3"          $R --rig-inlet 3
refuse "mode typo"                   2 "RIG_MODE=filed"       $R --rig-mode filed
refuse "cell size not a number"      2 "CELL_MM=abc"          $R --set CELL_MM=abc
refuse "cell size 0"                 2 "CELL_MM=0"            $R --set CELL_MM=0
refuse "cell that does not divide"   2 "whole number of cells" $R --set CELL_MM=1.5
refuse "tank without a cell size"    2 "needs CELL_MM"        $R --set TANK=0.526,0.1,0.1
refuse "contraction 0"               2 "RIG_CC=0"             $R --rig-cc 0
refuse "contraction 3"               2 "RIG_CC=3"             $R --rig-cc 3
refuse "negative hole"               2 "RIG_HOLE_MM=-1"       $R --rig-hole-mm -1
refuse "notch width 0"               2 "RIG_NOTCH_W_MM=0"     $R --rig-notch-w-mm 0
refuse "sill above the trough"       2 "RIG_SILL_MM=200"      $R --rig-sill-mm 200
refuse "plates outside the trough"   2 "RIG_PLATE_X=600"      $R --rig-plate-x 600,700,800
refuse "plate angle over 180"        2 "RIG_PLATE_DEG=200"    $R --rig-plate-deg 200,0,0
refuse "dye mask not 0/1"            2 "RIG_DYE=12345"        $R --rig-dye 12345
refuse "pins not 0/1"                2 "RIG_PINS=yes"         $R --rig-pins yes
refuse "two-phase in the rig"        2 "TWO_PHASE=1"          $R --set TWO_PHASE=1
refuse "backend as a start option"   2 "--set BACKEND"        $R --set BACKEND=cpu
refuse "unknown start option"        2 "not a start option"   $R --set NOTANOPTION=1
# ---- solver settings by name
refuse "param value not 0/1"         2 "filmEdgeBrake=abc"    $R --param filmEdgeBrake=abc
refuse "param value true"            0 "RIG "                 $R --param reseedAffine=true
refuse "param unknown"               2 "not a solver setting" $R --param notAParam=1
refuse "param built with the scene"  2 "built with"           $R --param borderThickness=3
refuse "param number garbage"        2 "pressureTol=1x"       $R --param pressureTol=1x
# ---- options of other scenes (were accepted and ignored)
refuse "--apic in the rig"           2 "not used by --scene rig" $R --apic 0
refuse "--density-projection"        2 "not used by --scene rig" $R --density-projection 0
refuse "--verify-state"              2 "not used by --scene rig" $R --verify-state 1
refuse "--truth-verify"              2 "not used by --scene rig" $R --truth-verify 1
refuse "--state 1"                   2 "not used by --scene rig" $R --state 1
refuse "--state 0 asks nothing"      0 "RIG "                    $R --state 0 --verify-state 0
refuse "--subgrid"                   2 "not used by --scene rig" $R --subgrid wale
# ---- numbers on the command line
refuse "--time not a number"         2 "not a number"         --scene rig --backend cpu --time abc --pictures 0
refuse "--fps garbage"               2 "not a number"         --scene rig --backend cpu --time 0.05 --fps 30x --pictures 0
refuse "test particle NaN"           2 "must be finite"       $R --test-particle 100,50,50,nan,0,0
refuse "deliberate error misspelt"   2 "not a deliberate error" $R --break no_pusch
# ---- a non-finite value stops the run (CPU here; the card's turn is the gate row "non-finite values stop the run")
refuse "NaN face stops the CPU run"  3 "RUN_ERROR non-finite values" $R --rig-mode filled --time 0.1 --break nan_face
# ---- the card that is not there (the card is hidden in this script)
refuse "rig, card asked, none there" 3 "RUN_ERROR no usable graphics card" --scene rig --time 0.05 --fps 30 --pictures 0
refuse "channel, card asked, none"   3 "RUN_ERROR no usable graphics card" --scene channel --time 0.05 --fps 30 --pictures 0 --state 0
refuse "card-only switch on the CPU" 2 "card only"            $R --film 1
# ---- 2026-12-04: a step cap under the smallest step was silently raised; recipe options in a scene the tool builds itself
refuse "rig, cap under the smallest step" 2 "below the smallest step" $R --dt-max 0.0005
refuse "channel, cap under the smallest step" 2 "below the smallest step" --scene channel --backend cpu --time 0.05 --fps 30 --pictures 0 --state 0 --dt-max 0.0005
refuse "channel, recipe option by --set" 2 "builds its solver from this tool" --scene channel --backend cpu --time 0.05 --fps 30 --pictures 0 --state 0 --set FIXES=1
# ---- 2026-12-04, second group (bug scan P2-S7, P2-C1, P2-D2, P2-E1 and the mirror of P2-O1): the rate schedule, the plates' dye
#      ports, a part-filled channel with an inlet, the rig's options in another scene, holes that lie partly in a wall
C="--scene channel --backend cpu --time 0.05 --fps 30 --pictures 0 --state 0"
refuse "rate change with rubbish"       2 "wants T:LPS"             $R --rate-at 0.02:0.2x
refuse "rate change above the range"    2 "wants T:LPS"             $R --rate-at 0.02:5
refuse "hole dye change, mask not 0/1"  2 "the mask wants"          $R --rig-dye-at 0.02:12
refuse "plate port option, ports off"   2 "dye ports are off"       $R --plate-dye-mm 3
refuse "plate mask not 0/1"             2 "wants 1 to 3 characters" $R --plate-dye 12
refuse "plate colours not 0..2"         2 "plate-dye-colours 0,7"   $R --plate-dye 111 --plate-dye-colours 0,7
refuse "plate port height rubbish"      2 "not a number"            $R --plate-dye 111 --plate-dye-y abc
refuse "plate port above the trough"    2 "plate-dye-y: wants"      $R --plate-dye 111 --plate-dye-y 50,500
refuse "plate change, time rubbish"     2 "plate-dye-at x:111"      $R --plate-dye 111 --plate-dye-at x:111
refuse "channel, inlet and part fill"   2 "fill-mm with an inlet"   $C --inlet 1 --fill-mm 60
refuse "rig option in the channel"      2 "used by --scene rig only" $C --rate-at 1:0.2
refuse "--film 1 in the channel"        2 "used by --scene rig only" $C --film 1
refuse "--film 0 asks nothing there"    2 "below the smallest step" $C --film 0 --dt-max 0.0005
refuse "rig start option in the channel" 2 "start option of the rig" $C --set RIG_MODE=filled
refuse "hole partly in a wall is named" 0 "RIG_WARNING hole=0 open_share" $R --time 0 --rig-hole-mm 40
refuse "overlapping holes are named"    0 "faces with another hole" $R --time 0 --rig-hole-mm 30
refuse "the standard holes are whole"   0 "partly_blocked=0 shared_faces=0" $R --time 0
refuse "--film 1 with a film start option" 2 "card only"            $R --film 1 --set FILM_BRAKE=1
refuse "lone-drop rule on the CPU"      2 "card only"               $R --param isolatedDropsBallistic=1
refuse "surface tension alone on the CPU" 2 "card only"             $R --surface-set 3
refuse "surface set that is not one"    2 "SURFACE=4"               $R --surface-set 4
refuse "step factor without tension"    2 "SURFACE_STEP"            $R --surface-set 1 --surface-step 0.5
# the ports keep a --set value (--plate-dye used to write its own defaults over it) and several places are coloured by place
"$W" $R --time 0 --set RIG_PLATE_DYE_RATE=2 --plate-dye 100 --plate-dye-where up,down --out "$OUT/pd" > "$OUT/pd.log" 2>&1 < /dev/null; rc=$?
up=$(grep "RIG_DYE_PORT plate=A where=up" "$OUT/pd.log" | grep -o "colour=[0-9]" | cut -d= -f2)
dn=$(grep "RIG_DYE_PORT plate=A where=down" "$OUT/pd.log" | grep -o "colour=[0-9]" | cut -d= -f2)
rate=$(grep "RIG_DYE_PORT plate=A where=up" "$OUT/pd.log" | grep -o "rate_ml_min=[0-9.]*" | cut -d= -f2)
if [ $rc -eq 0 ] && [ "$up" = 1 ] && [ "$dn" = 2 ] && [ "$rate" = 148.000 ]; then PASS=$((PASS + 1)); echo "PASS  plate ports: --set kept, colour by place   up green, down white, 148 mL/min (2 per mm x 74 mm)";
else FAIL=$((FAIL + 1)); echo "FAIL  plate ports: --set kept, colour by place   exit $rc, up colour ${up:-none} (want 1), down ${dn:-none} (want 2), rate ${rate:-none} (want 148.000)"; fi
# two rate changes given out of time order: the later one in time is the one in force at the end (the earlier of the command line won before)
"$W" $R --time 0.1 --rate-at 0.05:0.4 --rate-at 0.04:0.1 --out "$OUT/ra" > "$OUT/ra.log" 2>&1 < /dev/null; rc=$?
last=$(grep "^RIG_CHANGE" "$OUT/ra.log" | tail -1 | grep -o "lps=[0-9.]*" | cut -d= -f2)
sum=$(grep "^RIG mode=" "$OUT/ra.log" | grep -o "set_lps=[0-9.]*" | cut -d= -f2)
if [ $rc -eq 0 ] && [ "$sum" = 0.4000 ] && awk -v l="${last:-0}" 'BEGIN{exit !(l > 0.39 && l < 0.41)}'; then PASS=$((PASS + 1)); echo "PASS  rate changes go by time          last change $last L/s, summary set_lps=$sum";
else FAIL=$((FAIL + 1)); echo "FAIL  rate changes go by time          exit $rc, last change ${last:-none}, summary set_lps=${sum:-none} (want 0.4)"; fi
# ---- 2026-12-04 (bug scan D5, X12): what a record says.  A CPU run's water balance closes (the count of the water inside
#      lagged one step behind the inflow, so the last step's inflow read as lost); a start with water says so and leaves
#      the dry-floor measures out; the job record sums the delivered water over every hole
"$W" $R --time 0.3 --truth grid,params --out "$OUT/rec" > "$OUT/rec.log" 2>&1 < /dev/null; rc=$?
lost=$(grep "^RIG_FLOW" "$OUT/rec.log" | grep -o "lost_L=[-0-9.]*" | cut -d= -f2)
del=$(grep "^RIG_FLOW" "$OUT/rec.log" | grep -o "delivered_L=[0-9.]*" | cut -d= -f2)
job=$(grep "Nozzle delivered" "$OUT/rec/job.txt" 2>/dev/null | grep -o -E "[0-9.e-]+ of" | awk '{print $1}')
if [ $rc -eq 0 ] && awk -v l="${lost:-1}" -v d="${del:-0}" -v j="${job:-0}" 'BEGIN{exit !(d > 0.001 && l < 1e-6 && l > -1e-6 && j > 0.999 * d && j < 1.001 * d)}' \
   && grep -q "sum over 4 openings" "$OUT/rec/job.txt" && grep -q '"frames_by_kind"' "$OUT/rec/truth/run.json"; then
  PASS=$((PASS + 1)); echo "PASS  CPU record: balance and sums        delivered $del L, lost $lost, job record $job L over 4 openings";
else FAIL=$((FAIL + 1)); echo "FAIL  CPU record: balance and sums        exit $rc, delivered ${del:-none}, lost ${lost:-none}, job record ${job:-none}"; fi
"$W" $R --time 0.05 --rig-fill-mm 40 --truth grid,params --out "$OUT/wet" > "$OUT/wet.log" 2>&1 < /dev/null; rc=$?
if [ $rc -eq 0 ] && grep -q "^RIG_NOTE the trough starts with water (40.0 mm)" "$OUT/wet.log" && ! grep -q "^RIG_FRONT" "$OUT/wet.log" \
   && grep -q "at rest to 40 mm at the start" "$OUT/wet/job.txt" && grep -q '"start_fill_mm": *40' "$OUT/wet/truth/run.json"; then
  PASS=$((PASS + 1)); echo "PASS  a start with water is recorded     job.txt and run.json say 40 mm, the dry-floor measures are left out";
else FAIL=$((FAIL + 1)); echo "FAIL  a start with water is recorded     exit $rc, $(grep -c "^RIG_FRONT" "$OUT/wet.log") RIG_FRONT lines, $(grep -o '"start_fill_mm": *[0-9.]*' "$OUT/wet/truth/run.json" 2>/dev/null)"; fi
# ---- 2026-12-04 (bug scan P2-R2): a rig run repeated from its record takes the record's solver settings and checks the scene
"$W" $R --time 0.1 --hash 1 --truth grid,params --out "$OUT/r1" > "$OUT/r1.log" 2>&1 < /dev/null
"$W" --rerun "$OUT/r1/truth/run.json" --out "$OUT/r2" > "$OUT/r2.log" 2>&1 < /dev/null; rc=$?
h1=$(grep "^HASH" "$OUT/r1.log"); h2=$(grep "^HASH" "$OUT/r2.log")
sed -e 's/"sill_mm": *75/"sill_mm": 70/' "$OUT/r1/truth/run.json" > "$OUT/r1_sill.json"
"$W" --rerun "$OUT/r1_sill.json" --out "$OUT/r3" > "$OUT/r3.log" 2>&1 < /dev/null; rc3=$?
sed -e 's/"viscosity": *[0-9.e+-]*/"viscosity": 0.001/' "$OUT/r1/truth/run.json" > "$OUT/r1_visc.json"
"$W" --rerun "$OUT/r1_visc.json" --out "$OUT/r4" > "$OUT/r4.log" 2>&1 < /dev/null; rc4=$?
if [ $rc -eq 0 ] && [ -n "$h1" ] && [ "$h1" = "$h2" ] && grep -q "^RERUN .*params_differing=0 .*geometry=same" "$OUT/r2.log" \
   && [ $rc3 -eq 3 ] && grep -q "differs from the file in scene" "$OUT/r3.log" \
   && [ $rc4 -eq 0 ] && grep -q "^RERUN .*params_differing=1 .*changed=viscosity" "$OUT/r4.log" && [ "$(grep "^HASH" "$OUT/r4.log")" != "$h1" ]; then
  PASS=$((PASS + 1)); echo "PASS  rig rerun from its record          same hash; an edited sill is refused (exit 3); an edited setting is taken and changes the result";
else FAIL=$((FAIL + 1)); echo "FAIL  rig rerun from its record          rerun exit $rc, hashes \"$h1\" / \"$h2\", $(grep -c "^RERUN" "$OUT/r2.log") RERUN lines; edited sill exit $rc3; edited setting exit $rc4, $(grep "^RERUN" "$OUT/r4.log" | cut -c1-120)"; fi
# ---- 2026-12-04 (bug scan D4, D3): the exported water surface of a filled trough holds the water's volume from frame 0 on.
#      Before, frame 0 had no wall fill (1.7 % short, 93 mL less than frame 1) and frame 1 over-filled by 0.8 %; with the
#      fill from frame 0 on and the field ended at walls and solids (--surface-clip 1) both frames are within 0.11 %.
"$W" --scene rig --rig-mode filled --rig-lps 0.1 --backend cpu --time 0.034 --fps 30 --pictures 0 --truth surface,grid,params \
     --surface-wall-fill 1 --surface-clip 1 --out "$OUT/sf" > "$OUT/sf.log" 2>&1 < /dev/null; rc=$?
sf=$(python3 - "$OUT/sf/truth/frames.jsonl" <<'PY' 2>/dev/null
import json, sys
worst, fill0, n = 0.0, 0.0, 0
for line in open(sys.argv[1]):
    f = json.loads(line); n += 1
    worst = max(worst, abs(f["surface_inside_m3"] / f["liquid_m3"] - 1.0))
    if f["frame"] == 0: fill0 = f.get("surface_wall_fill_m3", 0.0)
print("%d %.5f %.3f" % (n, worst, 1e6 * fill0))
PY
)
if [ $rc -eq 0 ] && echo "$sf" | awk '{exit !($1 == 2 && $2 < 0.005 && $3 > 10)}'; then PASS=$((PASS + 1)); echo "PASS  exported surface holds the volume   frames, worst volume error, frame 0's wall fill (mL): $sf";
else FAIL=$((FAIL + 1)); echo "FAIL  exported surface holds the volume   exit $rc; frames, worst volume error (limit 0.005), frame 0's wall fill (mL): ${sf:-none}"; fi
# ---- two-phase stays off unless asked (TWO_PHASE=0 used to switch it ON)
"$W" --scene tap10 --backend cpu --time 0.02 --fps 50 --pictures 0 --state 0 --set TWO_PHASE=0 --out "$OUT/tp" > "$OUT/tp.log" 2>&1 < /dev/null; rc=$?
if [ $rc -eq 0 ] && grep -q "Two-phase air: no" "$OUT/tp/job.txt" 2>/dev/null; then PASS=$((PASS + 1)); echo "PASS  TWO_PHASE=0 is single phase        job.txt: Two-phase air: no";
else FAIL=$((FAIL + 1)); echo "FAIL  TWO_PHASE=0 is single phase        exit $rc, $(grep -h "Two-phase" "$OUT/tp/job.txt" 2>/dev/null | head -1)"; fi
# ---- a rate of 0 delivers nothing (it used to run 0.2 L/s)
"$W" $R --rig-lps 0 --time 0.1 --out "$OUT/z" > "$OUT/z.log" 2>&1 < /dev/null; rc=$?
d=$(grep -o "delivered_L=[0-9.eE+-]*" "$OUT/z.log" | head -1 | cut -d= -f2)
if [ $rc -eq 0 ] && [ -n "$d" ] && awk -v d="$d" 'BEGIN{exit !(d == 0)}'; then PASS=$((PASS + 1)); echo "PASS  rate 0 delivers nothing          delivered_L=$d";
else FAIL=$((FAIL + 1)); echo "FAIL  rate 0 delivers nothing          exit $rc delivered_L=${d:-none}"; fi
# ---- a run that stops early says so in its record (it used to write "complete": true and the planned frame count)
"$W" $R --rig-mode empty --time 0.1 --max-frame-steps 1 --truth grid,params --out "$OUT/s" > "$OUT/s.log" 2>&1 < /dev/null; rc=$?
if [ $rc -eq 3 ] && grep -q "RUN_STALL" "$OUT/s.log" && grep -q '"complete": *false' "$OUT/s/truth/run.json" && grep -q '"stopped"' "$OUT/s/truth/run.json"; then
  PASS=$((PASS + 1)); echo "PASS  stopped run is not complete        exit 3, run.json complete=false with the reason";
else FAIL=$((FAIL + 1)); echo "FAIL  stopped run is not complete        exit $rc, $(grep -o '"complete": *[a-z]*' "$OUT/s/truth/run.json" 2>/dev/null)"; fi
echo "OPTIONS_RESULT pass=$PASS fail=$FAIL"
rm -rf "$OUT"
[ "$FAIL" -eq 0 ]
