#!/bin/bash
set -e
ARM=${1:?usage: ./train_slova.sh plus|base [hydra overrides...]}; shift
TASKSET=${TASKSET:-r8}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=$HERE/slova_data
CODE=$(cd "$HERE/../slova" && pwd)
OUT=${OUT:-$HERE/runs}
case $ARM in
  plus) SUITE=so101_${TASKSET}_30hz_clip; LANG_DIM=512; NQ=15
        ARGS=(experiment=so101_slova suite.num_train_steps=30001 suite.save_every_steps=5000) ;;
  base) SUITE=so101_${TASKSET}_10hz_minilm; LANG_DIM=384; NQ=20
        ARGS=(experiment=so101_baseline batch_size=64 agent.lr=1e-4 agent.use_lr_schedule=false
              agent.use_policy_ema=false agent.use_random_crop=false align_coef=0 attn_mask=causal
              suite.num_train_steps=200001 suite.save_every_steps=50000) ;;
  *) echo "the first argument must be plus or base"; exit 1 ;;
esac
COMMON=(suite=so101 suite/task=so101_${TASKSET} dataloader=so101 suite.data_dir=$DATA suite.task.suite=$SUITE
        language_dim=$LANG_DIM num_queries=$NQ num_demos_per_task=30)
TAG=$ARM; [ "$TASKSET" != b8 ] && TAG=${ARM}_${TASKSET}
RUN=$OUT/${TAG}_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN" && cp "$DATA/$SUITE/norm_stats.json" "$DATA/$SUITE/tasks.json" "$RUN/"
echo "output directory: $RUN"
cd "$CODE" && exec ~/miniconda3/envs/slova/bin/python train.py "${COMMON[@]}" "${ARGS[@]}" "hydra.run.dir=$RUN" "$@"
