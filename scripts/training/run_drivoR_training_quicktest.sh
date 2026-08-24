#!/bin/bash

#SBATCH --job-name=drivoR_nav1_train
#SBATCH --output=/fs/nexus-projects/sim2real/aliu/DrivoR/my_dump/%x.out.%j
#SBATCH --error=/fs/nexus-projects/sim2real/aliu/DrivoR/my_dump/%x.out.%j

## Scale ntasks with gpus
#SBATCH --mem=32gb
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

## GAMMA training config
#SBATCH --time=01:00:00
#SBATCH --qos=huge-long
#SBATCH --account=gamma
#SBATCH --partition=gamma

# --------------------------- UPDATE THIS ---------------------------
CONFIG_NAME=crash_quicktest
CRASH_ROOT=/fs/nexus-projects/sim2real/aliu/DrivoR/CARE
RUN_EVAL=0
# --------------------------- UPDATE THIS ---------------------------

SCRIPT_PATH=$(readlink -f "$0")
EXP_ROOT=/fs/nexus-projects/sim2real/aliu/DrivoR/exp

# The scene filter selects logs by pickle file name, and generate_ras_logs.py
# names each pickle after its scene token rather than after the clip, so the
# names cannot be written down in the config -- they are read off the export.
CRASH_LOGS=$(ls "$CRASH_ROOT"/openscene_meta_datas/*.pkl 2>/dev/null \
    | xargs -r -n1 basename | sed 's/\.pkl$//' | paste -sd,)
if [ -z "$CRASH_LOGS" ]; then
    echo "No logs in $CRASH_ROOT/openscene_meta_datas. Run scripts/data/generate_ras_logs.py first."
    exit 1
fi

if [ -z "$SLURM_JOB_ID" ]; then
    EXPERIMENT=$(date +%Y-%m-%d)
    LOG_DIR=$EXP_ROOT/ke/$EXPERIMENT/$CONFIG_NAME/lightning_logs
    mkdir -p $LOG_DIR
    sbatch --job-name=$CONFIG_NAME --export=ALL,EXPERIMENT=$EXPERIMENT --output=$LOG_DIR/train_%x.out.%j --error=$LOG_DIR/train_%x.out.%j "$SCRIPT_PATH"
    exit 0
fi

eval "$(conda shell.bash hook)"
conda activate drivoR

export HOME="/fs/nexus-projects/sim2real/aliu"
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="$HOME/navsim/dataset/maps"
export NAVSIM_DEVKIT_ROOT="$HOME/DrivoR"
export NAVSIM_EXP_ROOT="$NAVSIM_DEVKIT_ROOT/exp"
export OPENSCENE_DATA_ROOT="$HOME/navsim/dataset"
export NAVSIM_TRAIN_METRIC_CACHE="$HOME/navsim/metric_cache_trainval"

export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1

# Dump ~10 model-input images to scripts/data/rasterized_images to check what the
# model actually receives. NOTE: the DEBUG blocks these read live in
# drivor_model_test_images.py, and drivor_agent.py imports plain drivor_model --
# so as things stand these two exports do nothing. To make them fire, point
# drivor_agent.py:10 at .drivor_model_test_images (the two files are otherwise
# identical; the debug code is env-gated and off unless DRIVOR_SAVE_IMAGES=1).
export DRIVOR_SAVE_IMAGES=1
export DRIVOR_SAVE_IMAGES_MAX=10

# Change to DrivoR root so relative backbone weight paths in drivoR.yaml resolve correctly
cd $NAVSIM_DEVKIT_ROOT

# PL's SLURMEnvironment uses SLURM_NTASKS=1 to set world_size=1, ignoring devices:8.
# Unset it so PL uses its subprocess launcher and respects the devices config.
unset SLURM_NTASKS

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training_full.py \
    --config-path $NAVSIM_DEVKIT_ROOT/my_configs \
    --config-name $CONFIG_NAME \
    'hydra.searchpath=[pkg://navsim.planning.script.config.common,pkg://navsim.planning.script.config.training]' \
    experiment_name=$EXPERIMENT \
    "train_logs=[$CRASH_LOGS]" \
    "val_logs=[$CRASH_LOGS]" \
    +trainer.params.devices=1 \
    trainer.params.strategy=auto \
    trainer.params.limit_train_batches=1 \
    trainer.params.limit_val_batches=1 \
    agent.num_gpus=1

# Kick off warmup eval on the last epoch checkpoint
if [ "$RUN_EVAL" != "1" ]; then
    echo "RUN_EVAL=0, skipping the warmup evaluation."
    exit 0
fi

CKPT_DIR=$EXP_ROOT/ke/$EXPERIMENT/$CONFIG_NAME/lightning_logs/version_$SLURM_JOB_ID/checkpoints
CHECKPOINT=$(find $CKPT_DIR -name "epoch*.ckpt" ! -name "best-*" | sort | tail -1)

if [ -z "$CHECKPOINT" ]; then
    echo "No last-epoch checkpoint found in $CKPT_DIR, skipping eval."
    exit 0
fi

EPOCH=$(basename $CHECKPOINT .ckpt | cut -d'-' -f1)
EVAL_JOB_NAME=eval_${CONFIG_NAME}_${EPOCH}_wp

sbatch --job-name=$EVAL_JOB_NAME \
       --output=$(dirname $CHECKPOINT)/%x.out.%j \
       --error=$(dirname $CHECKPOINT)/%x.out.%j << EOF
#!/bin/bash
#SBATCH --mem=120gb
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --ntasks=32
#SBATCH --time=10:00:00
#SBATCH --qos=huge-long
#SBATCH --account=gamma
#SBATCH --partition=gamma

eval "\$(conda shell.bash hook)"
conda activate drivoR

export HOME="/fs/nexus-projects/sim2real/aliu"
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="\$HOME/navsim/dataset/maps"
export NAVSIM_DEVKIT_ROOT="\$HOME/DrivoR"
export NAVSIM_EXP_ROOT="\$NAVSIM_DEVKIT_ROOT/exp"
export OPENSCENE_DATA_ROOT="\$HOME/navsim/dataset"
export SUBSCORE_PATH=\$NAVSIM_EXP_ROOT

cd \$NAVSIM_DEVKIT_ROOT

python \$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
    --config-path \$NAVSIM_DEVKIT_ROOT/my_configs \
    --config-name author_sim_eval_warmup \
    'hydra.searchpath=[pkg://navsim.planning.script.config.common,pkg://navsim.planning.script.config.training,pkg://navsim.planning.script.config.pdm_scoring]' \
    'hydra.output_subdir=null' \
    'hydra.run.dir=/tmp' \
    experiment_name=$EXPERIMENT \
    output_dir=$EXP_ROOT/ke/$EXPERIMENT/evaluations/$EVAL_JOB_NAME \
    agent.checkpoint_path=$CHECKPOINT
EOF
