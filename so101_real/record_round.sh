#!/bin/bash
set -e
cd "$(dirname "$0")"
source ./env.sh >/dev/null
PER=${PER:-5}
ROUNDS=${ROUNDS:-6}
ROOT=${ROOT:-~/.cache/huggingface/lerobot/$DATASET_USER}
export EPISODE_TIME=${EPISODE_TIME:-20}
export RESET_TIME=${RESET_TIME:-25}
HOME_ARGS=()
[ "${AUTO_HOME:-1}" = "1" ] && HOME_ARGS=(--home_pose="$PWD/home_pose.json")

SET=${SET:-r8}
case $SET in
main)
NAMES=(b8_t01_sponge_bowl  b8_t02_sponge_basket
       b8_t03_paste_bowl   b8_t04_paste_basket
       b8_t05_washp_bowl   b8_t06_washp_basket
       b8_t07_washs_bowl   b8_t08_washs_basket)
TASKS=("put the sponge in the bowl"
       "put the sponge in the basket"
       "put the toothpaste in the bowl"
       "put the toothpaste in the basket"
       "put the face wash next to the toothpaste in the bowl"
       "put the face wash next to the toothpaste in the basket"
       "put the face wash next to the sponge in the bowl"
       "put the face wash next to the sponge in the basket")
GLOSS=("sponge → bowl"               "sponge → basket"
       "toothpaste → bowl"               "toothpaste → basket"
       "face wash next to the toothpaste (left) → bowl" "face wash next to the toothpaste (left) → basket"
       "face wash next to the sponge (right) → bowl" "face wash next to the sponge (right) → basket")
;;
bowls)
NAMES=(b8_t09_lbowl_on_rbowl  b8_t10_rbowl_on_lbowl)
TASKS=("put the left bowl on the right bowl"
       "put the right bowl on the left bowl")
GLOSS=("bowl on the arm's left → onto the bowl on its right (image: right → left)" "bowl on the arm's right → onto the bowl on its left (image: left → right)")
;;
r8)
NAMES=(r8_t01_sponge_bowl  r8_t02_sponge_basket
       r8_t03_paste_bowl   r8_t04_paste_basket
       r8_t05_wash_bowl    r8_t06_wash_basket)
TASKS=("put the sponge in the bowl"
       "put the sponge in the basket"
       "put the toothpaste in the bowl"
       "put the toothpaste in the basket"
       "put the face wash in the bowl"
       "put the face wash in the basket")
GLOSS=("sponge → bowl" "sponge → basket" "toothpaste → bowl" "toothpaste → basket" "face wash → bowl" "face wash → basket")
;;
r8bowls)
NAMES=(r8_t07_lbowl_on_rbowl  r8_t08_rbowl_on_lbowl)
TASKS=("put the left bowl on the right bowl"
       "put the right bowl on the left bowl")
GLOSS=("bowl on the arm's left → onto the bowl on its right (image: right → left)" "bowl on the arm's right → onto the bowl on its left (image: left → right)")
;;
*) echo "SET must be main, bowls, r8 or r8bowls"; exit 1 ;;
esac
N=${#NAMES[@]}

count() {
  local d="$ROOT/$1"
  if [ ! -e "$d" ]; then echo 0; return; fi
  python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['total_episodes'])" \
    "$d/meta/info.json" 2>/dev/null || echo -1
}

status() {
  local tot=0
  printf "\n  %-3s %-22s %5s   %s\n" "#" "dataset" "eps" "instruction"
  for i in "${!NAMES[@]}"; do
    local c; c=$(count "${NAMES[$i]}")
    printf "  T%-2d %-22s %5s   %s\n" $((i+1)) "${NAMES[$i]}" "$c" "${TASKS[$i]}"
    [ "$c" -gt 0 ] && tot=$((tot+c))
  done
  echo "  total $tot / $((N*PER*ROUNDS)) episodes"
}

if [ "$1" = "status" ]; then status; exit 0; fi

MIN=999999
for n in "${NAMES[@]}"; do
  c=$(count "$n")
  if [ "$c" -lt 0 ]; then
    echo "Dataset $n exists but has no meta/info.json (most likely the last session stopped before its first episode was saved)."
    echo "Check $ROOT/$n, delete it if it is unused, and run again."; exit 1
  fi
  [ "$c" -lt "$MIN" ] && MIN=$c
done
ROUND=$(( MIN / PER + 1 ))
if [ "$ROUND" -gt "$ROUNDS" ]; then echo "All $ROUNDS rounds are recorded."; status; exit 0; fi
TARGET=$(( ROUND * PER ))

ORDER=$(python3 -c "import random;r=random.Random($ROUND);o=list(range($N));r.shuffle(o);print(' '.join(map(str,o)))")

echo
echo "################################################################"
echo "  round $ROUND / $ROUNDS   fill each task up to $TARGET episodes   (${EPISODE_TIME}s per episode, ${RESET_TIME}s reset)"
echo "################################################################"
echo "  Before starting:"
if [ "$SET" = r8 ]; then
echo "   1. On the table: bowl and basket (fixed) + sponge, toothpaste and one face wash. Place the three objects in this round's arrangement below$([ "${HINTS:-1}" = 0 ] && echo ', each randomly offset near its slot' || echo ', each with the given offset'):"
python3 placement.py setup --set r8 --round "$ROUND" ${DRY_RUN:+--dry} $([ "${HINTS:-1}" = 0 ] && echo --no-offsets)
if [ "${HINTS:-1}" = 0 ]; then
echo "   2. At each reset: take out only the object just placed in a container and put it back at a random spot near its slot for this round (left/right ±3 cm, far/near ±2 cm, same orientation); leave the other two in place"
echo "      Cycle through a 3x3 grid (left/centre/right × near/centre/far), corners included, not always the centre; place the object to be grasped next as randomly as the others"
else
echo "   2. At each reset: take out only the object just placed in a container and put it back where the hint box in the terminal says; leave the other two in place, straightening them only if knocked"
echo "      (Offsets need not be exact, ±0.5 cm is fine; what matters is a different position every time, never the centre)"
fi
echo "   3. Open the gripper wide before descending; do not pause at the start"
elif [ "$SET" = r8bowls ]; then
echo "   1. Only the two bowls on the table; SWAP the two bowls physically (every round). Before starting, place them with the offsets below:"
python3 placement.py setup --set r8bowls --round "$ROUND" ${DRY_RUN:+--dry} $([ "${HINTS:-1}" = 0 ] && echo --no-offsets)
if [ "${HINTS:-1}" = 0 ]; then
echo "   2. At each reset: take the stacked bowl off and put both bowls back at random spots near their markers (±2 cm left/right and far/near), cycling through a 3x3 grid"
else
echo "   2. At each reset: take the stacked bowl off and put both bowls back where the hint box in the terminal says"
fi
echo "   3. Use the same grasp in every episode (pinch the rim at the same place)"
elif [ "$SET" = main ]; then
echo "   1. SWAP the two face washes physically (every round, so that no individual tube's appearance is tied to a position)"
echo "   2. Check side by side that the two tubes look alike (not squeezed, caps straight); if not, replace BOTH"
echo "   3. At each reset: take out only the object placed in a container and put it back near its marker (±2-3 cm, ±15°, by eye); leave the other three in place, straightening them only if knocked"
echo "   4. Open the gripper wide before descending, do not pause at the start, grasp the upper third of the box"
else
echo "   1. Only the two bowls on the table, each on its tape marker; left/right are from the arm's view (standing behind the arm: the arm's left = the right of the top-camera image)"
echo "   2. SWAP the two bowls physically (every round, so that no individual bowl's appearance is tied to left or right)"
echo "   3. At each reset: take the stacked bowl off and put both bowls back on their markers (±2-3 cm by eye)"
echo "   4. Settle the grasp with teleoperation before recording, then use the same grasp in every episode (pinch the rim at the same place)"
fi
if [ ${#HOME_ARGS[@]} -gt 0 ]; then
echo "  Each episode (auto-homing on):"
echo "   demonstrate → press → (ends the episode)"
echo "   reset: arrange the objects + bring the arm roughly to the start pose with the leader → press →"
echo "   the follower homes automatically → press → to record the next episode (the closer the leader is to the start pose, the smaller the follower's jump at the start)"
fi
[ -z "$DRY_RUN" ] && read -rp "  Press Enter when ready..." _

k=0
for i in $ORDER; do
  k=$((k+1))
  n=${NAMES[$i]}; t=${TASKS[$i]}
  c=$(count "$n"); need=$(( TARGET - c ))
  echo
  echo "================================================================"
  printf "  task %d/$N of this round   T%d   %s\n" $k $((i+1)) "${GLOSS[$i]}"
  echo "  instruction: $t"
  if [ "$need" -le 0 ]; then echo "  $c episodes ≥ $TARGET already, skipped"; continue; fi
  echo "  $c episodes so far → recording $need"
  echo "================================================================"
  if [ "$c" -eq 0 ] && [ -e "$ROOT/$n" ]; then
    echo "  $n exists but has 0 episodes (the last session stopped before saving its first one); deleting the empty dataset and starting over"
    [ -z "$DRY_RUN" ] && rm -rf -- "${ROOT:?}/$n"
  fi
  EXTRA=(); [ "$c" -gt 0 ] && EXTRA=(--resume=true)
  if { [ "$SET" = r8 ] || [ "$SET" = r8bowls ]; } && [ "${HINTS:-1}" != 0 ]; then
    HINTS=$(mktemp --suffix=.json)
    python3 placement.py hints --set "$SET" --round "$ROUND" --task "$n" --start "$c" --n $((need + 5)) --out "$HINTS" ${DRY_RUN:+--dry}
    EXTRA+=(--reset_hints="$HINTS")
  fi
  if [ -n "$DRY_RUN" ]; then
    echo "  [DRY_RUN] ./record.sh $n $need \"$t\" ${EXTRA[*]} ${HOME_ARGS[*]}"
    continue
  fi
  read -rp "  Press Enter to start this task..." _
  ./record.sh "$n" "$need" "$t" "${EXTRA[@]}" "${HOME_ARGS[@]}"
done

echo; echo "Round $ROUND done."; status
if [ "$ROUND" = 3 ] && { [ "$SET" = r8 ] || [ "$SET" = r8bowls ]; }; then
  echo; echo "  ★ Rounds 1-3 = the first wave (every object has appeared in every slot). Stop here: check the placements and train the baseline before recording rounds 4-6."
fi
