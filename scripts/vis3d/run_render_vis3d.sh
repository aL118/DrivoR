#!/bin/bash

#SBATCH --job-name=vis3d_pipeline
#SBATCH --output=/fs/nexus-projects/sim2real/aliu/DrivoR/my_dump/%x.out.%j
#SBATCH --error=/fs/nexus-projects/sim2real/aliu/DrivoR/my_dump/%x.out.%j

#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

# Covers render *and* ego motion now that they are one job.
#SBATCH --time=07:00:00
#SBATCH --qos=default
#SBATCH --account=gamma
#SBATCH --partition=gamma

############################### CONFIG ###############################
VIDEO="${VIDEO:-beepbeep}"       # clip under data/$DATASET/
DATASET="${DATASET:-YTB}"        # dataset dir under data/ (YTB, CARE_YTB, ...)
RUN="${RUN-2}"                   # output subdir ("" = clip dir itself)

# Stages to run. 1 = GPU needed, so sbatch this rather than running it here.
RUN_STAGE1_MASKS=${RUN_STAGE1_MASKS:-0}   # objects (GroundingDINO+SAM)
RUN_STAGE1B_LANES=${RUN_STAGE1B_LANES:-0} # lane dividers (YOLOPv2)
RUN_STAGE2_DEPTH=${RUN_STAGE2_DEPTH:-0}   # point maps (UniDepth)
RUN_STAGE3_LIFT=${RUN_STAGE3_LIFT:-0}     # lift boxes + rasterize overlays (CPU)
RUN_STAGE4_VO=${RUN_STAGE4_VO:-1}         # ego trajectory (visual odometry)
EXPORT_NAVSIM=${EXPORT_NAVSIM:-1}         # navsim-format log; needs stage 3 and stage 4 output

# Where each skipped stage borrows its output from: a run subdir, or "" for
# the clip dir. They need not be the same place. Leaving one "" when the
# artifact is already in this run's own directory is fine -- see link_reused.
REUSE_MASKS_FROM="${REUSE_MASKS_FROM-}"
REUSE_LANES_FROM="${REUSE_LANES_FROM-}"              # "" + stage off = render without lanes
REUSE_DEPTH_FROM="${REUSE_DEPTH_FROM-}"

# 1 = temporally filter each track's heading and extent after lifting. Boxes are fit one
# frame at a time, so a heading can jump tens of degrees and come straight back
# (15% of frames moved >10 deg, 2% >30 deg), which the per-face palette turns
# into visible colour flicker as the top face grows or vanishes. Extent is worse
# still -- 12% of frames change a box's size by over a quarter and the 99th
# percentile is a doubling, which reads as the box wobbling like jello. Both
# filters are medians, so they delete those spikes outright while a genuine turn
# or collision passes through with no lag at all.
#
# Centre is never touched: lift_frames_to_3d.py anchors it to the mask, and
# moving it would slide the box off its own detection. Extent shrinkage is capped
# by MAX_SHRINK for the same reason -- boxes are lifted already shrunk to the
# edge of their coverage floor, so shrinking is the only direction that loses it.
SMOOTH_TRACKS=1
YAW_WINDOW=5                     # frames in the heading median window (odd)
YAW_INLIER_DEG=15                # headings within this of the median are averaged
SIZE_WINDOW=5                    # frames in the extent median window (odd)
SIZE_INLIER_FRAC=0.25            # extents within this fraction of the median are averaged
MAX_SHRINK=0.90                  # extent filter may not shrink a box below this x its lifted size
# Drop every box of a track seen in fewer than this many frames. A detection
# that fires once and is gone -- typically oncoming traffic across the divider,
# caught for a single frame -- pops a box into existence and out again, which
# reads worse in a video than simply not drawing it. 0 keeps them all.
MIN_TRACK_LEN=3
# ... and the mirror image: interpolate a track's box across dropouts of up to
# this many consecutive frames, so an object the detector momentarily loses does
# not blink out and back. 0 leaves the holes.
MAX_FILL=3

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

# --- Stage 4 and the export ---
VO_METHOD="${VO_METHOD:-openvo}" # pointcloud (CPU, metric) | openvo (GPU, learned)
KEEP_DEPTH=${KEEP_DEPTH:-1}      # 1 = keep point maps after VO (~25 MB/frame)
# Empty = write into the run directory itself, so the log and its sensor blobs
# land next to the boxes_3d.json and ego_poses.txt they were built from. Set an
# absolute path to write into a shared tree instead. Either way the log ends up
# at <root>/navsim_logs/$SPLIT/<clip>.pkl; scripts/data/generate_ras_logs.py is
# what links the per-clip copies into one directory for SceneLoader.
DATASET_ROOT="${DATASET_ROOT-}"
SPLIT="${SPLIT:-video}"
SOURCE_HZ=${SOURCE_HZ:-2}        # rate the frames were extracted at (process_ytb.py --hz)

# Stage 1 masks cache their vocabulary: masks from before 'traffic light'
# joined infer_frames.py contain none, so reusing them renders none.
# Stage 1b needs weights/yolopv2.pt:
#   curl -L -o weights/yolopv2.pt \
#     https://github.com/CAIC-AD/YOLOPv2/releases/download/V0.0.1/yolopv2.pt
######################################################################

set -euo pipefail
eval "$(conda shell.bash hook)"

# One env for every stage. `set +u` around the activation because conda's own
# activation scripts read unset variables (binutils' ADDR2LINE and friends),
# which is fatal under `set -u`.
set +u
conda activate vis3d
set -u

BASE=/fs/nexus-projects/sim2real/aliu/DrivoR
PROJECT_ROOT=$BASE/vis3d
cd $PROJECT_ROOT

VIDEO_DIR=$BASE/data/$DATASET/$VIDEO
FRAMES_DIR=$VIDEO_DIR/frames     # shared input, not per-run
OUTPUT_DIR=$VIDEO_DIR${RUN:+/$RUN}
mkdir -p "$OUTPUT_DIR"

# $1: run subdir to borrow from, $2: filename.
# Writes follow symlinks -- never enable a stage whose output is linked in.
link_reused () {
    local reuse_dir="$VIDEO_DIR${1:+/$1}"
    if [ "$OUTPUT_DIR" = "$reuse_dir" ]; then return; fi
    # Nothing named to borrow from, but the artifact is already sitting in this
    # run's own directory -- the normal case once the render half has been run
    # and only the ego-motion half is being re-run. Leave it where it is rather
    # than hunting for a copy in the clip dir that was never meant to exist.
    if [ -z "$1" ] && [ -e "$OUTPUT_DIR/$2" ]; then return; fi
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
# GroundingDINO's custom CUDA op is deliberately *not* built: its source includes
# <THC/THCAtomics.cuh>, a header PyTorch deleted after 1.12, so the extension
# cannot compile against any modern torch -- which is what used to pin this
# stage to a separate py3.8/torch-1.12 env ('zs3d'). ms_deform_attn.py now
# falls back to GroundingDINO's own pure-PyTorch deformable attention, which
# still runs on the GPU and reproduced the compiled op's boxes and scores to
# six decimals on the same frame. No compiler, no cuda module, no build step.
if [ "$RUN_STAGE1_MASKS" = 1 ]; then
    python infer_frames.py --frames_dir $FRAMES_DIR --output_dir $OUTPUT_DIR --save_vis
else
    link_reused "$REUSE_MASKS_FROM" mask_results_preds.json
fi

# --- Stage 1b: lane dividers ---
# Needs nothing but cv2/numpy/torch to load the TorchScript checkpoint; it
# lived in a separate env only because the old stage-1 pin held this one at
# torch 1.12, which cannot load it.
if [ "$RUN_STAGE1B_LANES" = 1 ]; then
    python detect_lanes.py --frames_dir $FRAMES_DIR --output_dir $OUTPUT_DIR \
        --threshold $LANE_THRESHOLD
elif [ -n "$REUSE_LANES_FROM" ]; then
    link_reused "$REUSE_LANES_FROM" lane_masks
fi
# Lanes are optional: lift them only if masks actually landed.
if [ -e "$OUTPUT_DIR/lane_masks" ]; then LANE_FLAG="--lane_masks"; else LANE_FLAG=""; fi

# --- Stage 2: point maps ---
# The env's torch 2.2.0 / numpy 1.26.4 / xformers 0.0.24 pins exist for this
# stage -- see requirements.txt. UniDepth's decoder uses
# xformers' NystromAttention, which xformers deleted along with the rest of its
# research components after 0.0.24, so the pin is what makes this stage share
# an env at all rather than a preference for old torch.
if [ "$RUN_STAGE2_DEPTH" = 1 ]; then
    python infer_unidepth_on_frames.py --frames_dir $FRAMES_DIR --output_dir $OUTPUT_DIR
else
    link_reused "$REUSE_DEPTH_FROM" samples-pseudodepth
fi

# --- Stage 3: lift + rasterize (CPU) ---
# Uses only cv2/numpy/tqdm/pycocotools; needs no GPU even though the env
# carries torch for the stages above.
if [ "$RUN_STAGE3_LIFT" = 1 ]; then
    # --frames_dir: traffic-light states are read off the frame pixels, and it
    # drives the lane pass's frame list.
    python lift_frames_to_3d.py --output_dir $OUTPUT_DIR --frames_dir $FRAMES_DIR $LANE_FLAG

    # --- Stage 3b: temporal heading + extent filter (CPU) ---
    # Rewrites boxes_3d.json in place: --in_place leaves every surviving box where the
    # lifter anchored it and preserves every other field, so this is safe to re-run
    # without re-lifting. Still idempotent with MIN_TRACK_LEN and MAX_FILL on -- a
    # second pass re-associates the survivors into the same tracks, all of them long
    # enough and none of them with a hole left to fill.
    if [ "$SMOOTH_TRACKS" = 1 ]; then
        python smooth_boxes.py --output_dir $OUTPUT_DIR --in_place \
            --yaw_window $YAW_WINDOW --yaw_inlier_deg $YAW_INLIER_DEG \
            --size_window $SIZE_WINDOW --size_inlier_frac $SIZE_INLIER_FRAC \
            --max_shrink $MAX_SHRINK --min_track_len $MIN_TRACK_LEN --max_fill $MAX_FILL \
            --out $OUTPUT_DIR/boxes_3d.json
    fi

    # raster_frames.py imports renderer.py locally, so run it from visualization/.
    if [ "$DEBUG_OVERLAY" = 1 ]; then DEBUG_FLAG="--debug"; else DEBUG_FLAG=""; fi
    (cd visualization && python raster_frames.py --output_dir $OUTPUT_DIR \
        --frames_dir $FRAMES_DIR --overlay_alpha $OVERLAY_ALPHA $DEBUG_FLAG)
fi

# --- Stage 4: visual odometry ---
# pointcloud is CPU (numpy/opencv/pycocotools); openvo needs the GPU and its
# correlation CUDA extension, which is rebuilt for
# this env rather than used as the py3.9 binary it shipped as -- see
# scripts/vis3d/openvo-correlation-cxx17.patch. estimate_ego_motion.py still
# imports my_inference lazily, so the pointcloud path never touches it.
if [ "$RUN_STAGE4_VO" = 1 ]; then
    python estimate_ego_motion.py --frames_dir $FRAMES_DIR --output_dir $OUTPUT_DIR \
        --scene $VIDEO --method $VO_METHOD

    # Always plot the result. A trajectory is easy to accept on one summary number
    # and wrong in a way only the shape shows: changelane's pointcloud run had a
    # healthy median 35 km/h while its path was a random walk that covered 601 m to
    # get 48 m from the start.
    python plot_ego_trajectory.py --output_dir $OUTPUT_DIR --hz $SOURCE_HZ \
        --title "$VIDEO${RUN:+/$RUN}  $VO_METHOD VO"
fi

# Point maps are only needed to lift boxes/lanes and to run pointcloud VO; both
# are behind us by here, so this is the last chance to drop them.
if [ "$KEEP_DEPTH" != 1 ]; then
    rm -rf "$OUTPUT_DIR/samples-pseudodepth"
    echo "Removed point maps; re-run with RUN_STAGE2_DEPTH=1 if you need to re-lift boxes or lanes."
fi

# --- navsim-format log, now with ego poses ---
if [ "$EXPORT_NAVSIM" = 1 ]; then
    python export_navsim_logs.py --output_dir $OUTPUT_DIR --frames_dir $FRAMES_DIR \
        --dataset_root "${DATASET_ROOT:-$OUTPUT_DIR}" --split $SPLIT --log_name $VIDEO \
        --source_hz $SOURCE_HZ --poses $OUTPUT_DIR/ego_poses.txt
fi
