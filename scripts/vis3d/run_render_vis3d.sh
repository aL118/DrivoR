#!/bin/bash

#SBATCH --job-name=vis3d_pipeline
#SBATCH --output=/fs/nexus-projects/sim2real/aliu/DrivoR/my_dump/%x.out.%j
#SBATCH --error=/fs/nexus-projects/sim2real/aliu/DrivoR/my_dump/%x.out.%j

#SBATCH --mem=32gb
# rtxa5000 specifically: openvo's correlation op is a prebuilt CUDA extension
# (py3.9 + torch 2.0.1) and stage 4 is the only stage fussy about the card.
# Drop back to gpu:1 if you only ever run the render half.
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

# Covers render *and* ego motion now that they are one job.
#SBATCH --time=07:00:00
#SBATCH --qos=default
#SBATCH --account=gamma
#SBATCH --partition=gamma

############################### CONFIG ###############################
VIDEO="beepbeep"                 # clip under data/YTB/
RUN="2"      # output subdir ("" = clip dir itself)

# Stages to run. 1 = GPU needed, so sbatch this rather than running it here.
RUN_STAGE1_MASKS=0               # objects (GroundingDINO+SAM)
RUN_STAGE1B_LANES=0              # lane dividers (YOLOPv2)
RUN_STAGE2_DEPTH=0               # point maps (UniDepth)
RUN_STAGE3_LIFT=0                # lift boxes + rasterize overlays (CPU)
RUN_STAGE4_VO=1                  # ego trajectory (visual odometry)
EXPORT_NAVSIM=1                  # navsim-format log; needs stage 3 and stage 4 output

# Where each skipped stage borrows its output from: a run subdir, or "" for
# the clip dir. They need not be the same place. Leaving one "" when the
# artifact is already in this run's own directory is fine -- see link_reused.
REUSE_MASKS_FROM=""
REUSE_LANES_FROM=""              # "" + stage off = render without lanes
REUSE_DEPTH_FROM=""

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
VO_METHOD="openvo"               # pointcloud (CPU, metric) | openvo (GPU, learned)
KEEP_DEPTH=1                     # 1 = keep point maps after VO (~25 MB/frame)
# Empty = write into the run directory itself, so the log and its sensor blobs
# land next to the boxes_3d.json and ego_poses.txt they were built from. Set an
# absolute path to write into a shared tree instead. Either way the log ends up
# at <root>/navsim_logs/$SPLIT/<clip>.pkl; scripts/data/generate_ras_logs.py is
# what links the per-clip copies into one directory for SceneLoader.
DATASET_ROOT=""
SPLIT="video"
SOURCE_HZ=2                      # rate the frames were extracted at (process_ytb.py --hz)

# Stage 1 masks cache their vocabulary: masks from before 'traffic light'
# joined infer_frames.py contain none, so reusing them renders none.
# Stage 1b needs weights/yolopv2.pt:
#   curl -L -o weights/yolopv2.pt \
#     https://github.com/CAIC-AD/YOLOPv2/releases/download/V0.0.1/yolopv2.pt
######################################################################

set -euo pipefail
eval "$(conda shell.bash hook)"

# The openvo env ships binutils, whose conda activation script reads unset
# variables (ADDR2LINE and friends) -- fatal under `set -u`. Only that env has
# them, but every activation goes through this wrapper so the pipeline does not
# depend on which stage happens to run first.
activate () {
    set +u
    conda activate "$1"
    set -u
}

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
if [ "$RUN_STAGE1_MASKS" = 1 ]; then
    # The one stage still on the legacy zs3d env: torch==1.12.1, pinned for
    # GroundingDINO's custom CUDA op, whose extension is built for py3.8 only
    # (_C.cpython-38-x86_64-linux-gnu.so). vis3d is py3.11 with no torch at all,
    # so it is not a drop-in replacement for this stage.
    activate zs3d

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
    activate unidepth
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
    activate unidepth
    python infer_unidepth_on_frames.py --frames_dir $FRAMES_DIR --output_dir $OUTPUT_DIR
else
    link_reused "$REUSE_DEPTH_FROM" samples-pseudodepth
fi

# --- Stage 3: lift + rasterize (CPU) ---
# vis3d env: cv2/numpy/tqdm/pycocotools only, no torch.
if [ "$RUN_STAGE3_LIFT" = 1 ]; then
    activate vis3d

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
# pointcloud runs on CPU in vis3d (numpy/opencv/pycocotools); openvo needs its
# own env: py3.9 + torch 2.0.1, matching the prebuilt correlation CUDA op.
# estimate_ego_motion.py imports my_inference lazily, so the pointcloud path
# never touches the openvo package.
if [ "$RUN_STAGE4_VO" = 1 ]; then
    if [ "$VO_METHOD" = "openvo" ]; then activate openvo; else activate vis3d; fi
    python estimate_ego_motion.py --frames_dir $FRAMES_DIR --output_dir $OUTPUT_DIR \
        --scene $VIDEO --method $VO_METHOD

    # Always plot the result. A trajectory is easy to accept on one summary number
    # and wrong in a way only the shape shows: changelane's pointcloud run had a
    # healthy median 35 km/h while its path was a random walk that covered 601 m to
    # get 48 m from the start. drivoR rather than the VO env because vis3d has no
    # matplotlib and the plotter only reads the pose file.
    activate drivoR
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
    activate vis3d
    python export_navsim_logs.py --output_dir $OUTPUT_DIR --frames_dir $FRAMES_DIR \
        --dataset_root "${DATASET_ROOT:-$OUTPUT_DIR}" --split $SPLIT --log_name $VIDEO \
        --source_hz $SOURCE_HZ --poses $OUTPUT_DIR/ego_poses.txt
fi
