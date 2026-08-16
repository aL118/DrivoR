#!/bin/bash

#SBATCH --job-name=vis3d_render
#SBATCH --output=/fs/nexus-projects/sim2real/aliu/DrivoR/my_dump/%x.out.%j
#SBATCH --error=/fs/nexus-projects/sim2real/aliu/DrivoR/my_dump/%x.out.%j

#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

#SBATCH --time=07:00:00
#SBATCH --qos=default
#SBATCH --account=gamma
#SBATCH --partition=gamma

eval "$(conda shell.bash hook)"

BASE=/fs/nexus-projects/sim2real/aliu/DrivoR
PROJECT_ROOT=$BASE/vis3d
cd $PROJECT_ROOT

################# VIDEO #################
VIDEO="beepbeep"
# Subdirectory under data/YTB/$VIDEO to write this run's outputs into, so a
# rerun doesn't clobber the previous one. Empty writes straight into
# data/YTB/$VIDEO (the original behaviour).
RUN="v2"

# Which stages to run. Stages 1 and 2 are the expensive GPU ones and their
# output depends only on the frames, so a rerun that only changes stage-3 code
# should set them to 0 and point at an existing run's outputs (see REUSE_FROM).
# Setting either to 1 requires a GPU node -- sbatch this script, don't run it
# on the login node.
RUN_STAGE1_MASKS=0
RUN_STAGE2_DEPTH=0

# When a stage is skipped, symlink its outputs in from this run directory
# (relative to data/YTB/$VIDEO, or empty for that directory itself).
# WARNING: those symlinks point at the *other* run's files, and writes follow
# symlinks -- so never enable a stage while its output is symlinked in, or it
# will overwrite the run you were reusing.
REUSE_FROM=""
#########################################
# Frames are this pipeline's *input* (extracted once by process_ytb.sh), so
# they stay shared across runs rather than being duplicated per RUN.
FRAMES_DIR=$BASE/data/YTB/$VIDEO/frames
VIDEO_DIR=$BASE/data/YTB/$VIDEO
OUTPUT_DIR=$VIDEO_DIR${RUN:+/$RUN}
REUSE_DIR=$VIDEO_DIR${REUSE_FROM:+/$REUSE_FROM}
mkdir -p "$OUTPUT_DIR"

# Fail loudly rather than letting a later stage run on a half-written or
# missing input from an earlier one.
set -euo pipefail

link_reused () {  # $1: filename to borrow from REUSE_DIR
    if [ "$OUTPUT_DIR" = "$REUSE_DIR" ]; then return; fi
    if [ ! -e "$REUSE_DIR/$1" ]; then
        echo "Cannot reuse $1: $REUSE_DIR/$1 does not exist." >&2
        exit 1
    fi
    ln -sfn "$(realpath --relative-to="$OUTPUT_DIR" "$REUSE_DIR/$1")" "$OUTPUT_DIR/$1"
}

# --- Stage 1: GroundingDINO + SAM mask inference ---
# zs3d env: torch==1.12.1, pinned for GroundingDINO's CUDA 11.3 custom op.
conda activate zs3d

if [ "$RUN_STAGE1_MASKS" = 1 ]; then
    # Note: using 11.8 (not 11.3, which matches torch's cu113 build) because
    # torch 1.12.1's cpp_extension.py hardcodes a g++ <=10.0.0 requirement for
    # CUDA 11.3, but this node only has g++ 11.5.0 installed. CUDA versions past
    # 11.4 aren't in that hardcoded table, so the g++ version check is skipped
    # (just a warning) instead of hard-failing. Major version (11) still matches
    # torch.version.cuda, so the separate CUDA-version-mismatch check also just warns.
    module load cuda/11.8.0
    export BUILD_WITH_CUDA=True

    # Build GroundingDINO's custom deformable-attention CUDA op (groundingdino._C).
    # Needs to run on a GPU node: setup.py requires torch.cuda.is_available() to
    # pick the CUDA build path. Without this, ms_deform_attn.py fails at inference
    # time with `NameError: name '_C' is not defined`. Safe to re-run; setuptools
    # skips already-built object files.
    (cd Grounded-Segment-Anything/GroundingDINO && python setup.py build_ext --inplace)

    python infer_frames.py --frames_dir $FRAMES_DIR --output_dir $OUTPUT_DIR --save_vis
else
    link_reused mask_results_preds.json
fi

# --- Stage 2: pseudo-depth inference ---
# Dedicated unidepth env, separate from zs3d: UniDepth needs torch>=2.2,
# incompatible with zs3d's torch==1.12.1. No custom CUDA extension build is
# needed here, just prebuilt cu121 wheels.
if [ "$RUN_STAGE2_DEPTH" = 1 ]; then
    conda activate unidepth
    python infer_unidepth_on_frames.py --frames_dir $FRAMES_DIR --output_dir $OUTPUT_DIR
else
    link_reused samples-pseudodepth
fi

# --- Stage 3: lift to 3D boxes + rasterize overlays ---
# lift_frames_to_3d.py and visualization/raster_frames.py (renderer.py) are
# pure numpy/opencv -- no torch/CUDA -- so this runs CPU-only, back in zs3d
# env. Fast enough (~2 min for 163 frames) to run outside sbatch if the
# earlier stages are already cached.
conda activate zs3d

python lift_frames_to_3d.py --output_dir $OUTPUT_DIR

# raster_frames.py imports renderer.py as a local module (no package install),
# so it must run from visualization/. --frames_dir additionally writes
# vis3d_overlay/ (rasterized boxes alpha-blended onto the original frames).
(cd visualization && python raster_frames.py --output_dir $OUTPUT_DIR --frames_dir $FRAMES_DIR)
