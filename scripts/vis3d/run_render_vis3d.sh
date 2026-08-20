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

############################### CONFIG ###############################
VIDEO="changelane"                 # clip under data/YTB/
RUN="smooth"      # output subdir ("" = clip dir itself)

# Stages to run. 1 = GPU needed, so sbatch this rather than running it here.
RUN_STAGE1_MASKS=1               # objects (GroundingDINO+SAM)
RUN_STAGE1B_LANES=1              # lane dividers (YOLOPv2)
RUN_STAGE2_DEPTH=1               # point maps (UniDepth)

# Where each skipped stage borrows its output from: a run subdir, or "" for
# the clip dir. They need not be the same place.
REUSE_MASKS_FROM=""
REUSE_LANES_FROM=""              # "" + stage off = render without lanes
REUSE_DEPTH_FROM=""

LANE_THRESHOLD=0.5               # lane-line probability cut
OVERLAY_ALPHA=0.6                # raster opacity over the frame

# 1 = annotate vis3d_overlay/ with per-box diagnostics: amber sight lines from
# the ego origin out to each object's ground track, a riser up to the box
# centre, and the fitted heading as an arrow -- red when that heading has
# collapsed onto the sight line (the box is then a rod pointed at the camera,
# fitted to depth smear rather than to the object), green otherwise. Labels
# carry the fitted extent in metres, so a box that merely looks small on screen
# can be told apart from one that is small in metres. Stage 3 also prints a
# size sanity check against per-class priors, which is what catches a wrong
# focal length -- the one error nothing else in the pipeline can see.
DEBUG_OVERLAY=0

# Stage 1 masks cache their vocabulary: masks from before 'traffic light'
# joined infer_frames.py contain none, so reusing them renders none.
# Stage 1b needs weights/yolopv2.pt:
#   curl -L -o weights/yolopv2.pt \
#     https://github.com/CAIC-AD/YOLOPv2/releases/download/V0.0.1/yolopv2.pt
######################################################################

set -euo pipefail
eval "$(conda shell.bash hook)"

BASE=/fs/nexus-projects/sim2real/aliu/DrivoR
PROJECT_ROOT=$BASE/vis3d
cd $PROJECT_ROOT

VIDEO_DIR=$BASE/data/YTB/$VIDEO
FRAMES_DIR=$VIDEO_DIR/frames     # shared input, not per-run
OUTPUT_DIR=$VIDEO_DIR${RUN:+/$RUN}
mkdir -p "$OUTPUT_DIR"

# $1: run subdir to borrow from, $2: filename.
# Writes follow symlinks -- never enable a stage whose output is linked in.
link_reused () {
    local reuse_dir="$VIDEO_DIR${1:+/$1}"
    if [ "$OUTPUT_DIR" = "$reuse_dir" ]; then return; fi
    if [ ! -e "$reuse_dir/$2" ]; then
        if [ -L "$reuse_dir/$2" ]; then   # dangling link: -e is false for it too
            echo "Cannot reuse $2: $reuse_dir/$2 -> $(readlink "$reuse_dir/$2") is missing." >&2
        else
            echo "Cannot reuse $2: $reuse_dir/$2 does not exist." >&2
        fi
        exit 1
    fi
    ln -sfn "$(realpath --relative-to="$OUTPUT_DIR" "$reuse_dir/$2")" "$OUTPUT_DIR/$2"
}

# --- Stage 1: object masks ---
if [ "$RUN_STAGE1_MASKS" = 1 ]; then
    # The one stage still on the legacy zs3d env: torch==1.12.1, pinned for
    # GroundingDINO's custom CUDA op, whose extension is built for py3.8 only
    # (_C.cpython-38-x86_64-linux-gnu.so). Everything else has moved to vis3d.
    conda activate zs3d

    # cuda 11.8, not the 11.3 matching torch's build: torch 1.12's
    # cpp_extension hard-fails g++ >10 on 11.3, and this node has 11.5.
    module load cuda/11.8.0
    export BUILD_WITH_CUDA=True

    # Builds groundingdino._C; needs a GPU node. Safe to re-run.
    (cd Grounded-Segment-Anything/GroundingDINO && python setup.py build_ext --inplace)

    python infer_frames.py --frames_dir $FRAMES_DIR --output_dir $OUTPUT_DIR --save_vis
else
    link_reused "$REUSE_MASKS_FROM" mask_results_preds.json
fi

# --- Stage 1b: lane dividers ---
# unidepth env: TorchScript checkpoint, won't load under torch 1.12.
if [ "$RUN_STAGE1B_LANES" = 1 ]; then
    conda activate unidepth
    python detect_lanes.py --frames_dir $FRAMES_DIR --output_dir $OUTPUT_DIR \
        --threshold $LANE_THRESHOLD
elif [ -n "$REUSE_LANES_FROM" ]; then
    link_reused "$REUSE_LANES_FROM" lane_masks
fi
# Lanes are optional: lift them only if masks actually landed.
if [ -e "$OUTPUT_DIR/lane_masks" ]; then LANE_FLAG="--lane_masks"; else LANE_FLAG=""; fi

# --- Stage 2: point maps ---
# unidepth env: needs torch>=2.2, incompatible with both vis3d (no torch) and
# the torch 1.12 pin that stage 1 still requires.
if [ "$RUN_STAGE2_DEPTH" = 1 ]; then
    conda activate unidepth
    python infer_unidepth_on_frames.py --frames_dir $FRAMES_DIR --output_dir $OUTPUT_DIR
else
    link_reused "$REUSE_DEPTH_FROM" samples-pseudodepth
fi

# --- Stage 3: lift + rasterize (CPU) ---
# vis3d env: cv2/numpy/tqdm/pycocotools only, no torch.
conda activate vis3d

# --frames_dir: traffic-light states are read off the frame pixels, and it
# drives the lane pass's frame list.
python lift_frames_to_3d.py --output_dir $OUTPUT_DIR --frames_dir $FRAMES_DIR $LANE_FLAG

# raster_frames.py imports renderer.py locally, so run it from visualization/.
if [ "$DEBUG_OVERLAY" = 1 ]; then DEBUG_FLAG="--debug"; else DEBUG_FLAG=""; fi
(cd visualization && python raster_frames.py --output_dir $OUTPUT_DIR \
    --frames_dir $FRAMES_DIR --overlay_alpha $OVERLAY_ALPHA $DEBUG_FLAG)
