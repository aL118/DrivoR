#!/bin/bash

#SBATCH --job-name=vis3d_ego_motion
#SBATCH --output=/fs/nexus-projects/sim2real/aliu/DrivoR/my_dump/%x.out.%j
#SBATCH --error=/fs/nexus-projects/sim2real/aliu/DrivoR/my_dump/%x.out.%j

#SBATCH --mem=32gb
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

#SBATCH --time=07:00:00
#SBATCH --qos=default
#SBATCH --account=gamma
#SBATCH --partition=gamma

############################### CONFIG ###############################
VIDEO="beepbeep"                 # clip under data/YTB/
RUN="with_lanes_and_lights"      # run subdir ("" = clip dir itself)

RUN_DEPTH=1                      # point maps (UniDepth); 0 if already present
KEEP_DEPTH=1                     # 1 = keep point maps after VO (~25 MB/frame)

VO_METHOD="pointcloud"           # pointcloud (CPU, metric) | openvo (GPU, learned)

EXPORT_NAVSIM=1                  # also write the navsim-format log
DATASET_ROOT="/fs/nexus-projects/sim2real/aliu/DrivoR/data/YTB/navsim_export"
SPLIT="video"
SOURCE_HZ=10                     # rate the frames were extracted at
######################################################################

set -euo pipefail
eval "$(conda shell.bash hook)"

# The openvo env ships binutils, whose conda activation script reads unset
# variables (ADDR2LINE and friends) -- fatal under `set -u`. Only that env has
# them, which is why run_render_vis3d.sh never hit this.
activate () {
    set +u
    conda activate "$1"
    set -u
}

BASE=/fs/nexus-projects/sim2real/aliu/DrivoR
cd $BASE/vis3d

VIDEO_DIR=$BASE/data/YTB/$VIDEO
FRAMES_DIR=$VIDEO_DIR/frames
OUTPUT_DIR=$VIDEO_DIR${RUN:+/$RUN}

# A dangling samples-pseudodepth symlink (its run was deleted) reads as
# missing to -e, so this also catches that case rather than failing later.
if [ "$RUN_DEPTH" = 1 ] || [ ! -e "$OUTPUT_DIR/samples-pseudodepth" ]; then
    rm -f "$OUTPUT_DIR/samples-pseudodepth"   # drop a dangling link, if any
    activate unidepth
    python infer_unidepth_on_frames.py --frames_dir $FRAMES_DIR --output_dir $OUTPUT_DIR
fi

# --- Visual odometry ---
# pointcloud runs on CPU in vis3d (numpy/opencv/pycocotools); openvo needs its
# own env: py3.9 + torch 2.0.1, matching the prebuilt correlation CUDA op.
# estimate_ego_motion.py imports my_inference lazily, so the pointcloud path
# never touches the openvo package.
if [ "$VO_METHOD" = "openvo" ]; then activate openvo; else activate vis3d; fi
python estimate_ego_motion.py --frames_dir $FRAMES_DIR --output_dir $OUTPUT_DIR \
    --scene $VIDEO --method $VO_METHOD

if [ "$KEEP_DEPTH" != 1 ]; then
    rm -rf "$OUTPUT_DIR/samples-pseudodepth"
    echo "Removed point maps; re-run with RUN_DEPTH=1 if you need to re-lift boxes or lanes."
fi

# --- navsim-format log, now with ego poses ---
if [ "$EXPORT_NAVSIM" = 1 ]; then
    activate vis3d
    python export_navsim_logs.py --output_dir $OUTPUT_DIR --frames_dir $FRAMES_DIR \
        --dataset_root $DATASET_ROOT --split $SPLIT --log_name $VIDEO \
        --source_hz $SOURCE_HZ --poses $OUTPUT_DIR/ego_poses.txt
fi
