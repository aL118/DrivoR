#!/bin/bash
# Submit one run_render_vis3d.sh job per clip in a dataset directory.
#
# run_render_vis3d.sh renders a single clip and takes its config from the
# environment (VIDEO, DATASET, the stage flags, ...), so batching it is just a
# loop of sbatch calls with those exported -- one job per clip, so a clip that
# fails takes only itself down and the rest keep their own GPU.
#
#   ./run_render_dataset.sh                    # every clip in data/$DATASET
#   ./run_render_dataset.sh blocker ice_road   # only these clips
#   DRY_RUN=1 ./run_render_dataset.sh          # print the sbatch lines, submit nothing
#   FORCE=1 ./run_render_dataset.sh            # re-run clips that already have output
#   LOCAL=1 ./run_render_dataset.sh blocker    # run here instead of submitting
#
# Run it directly rather than sbatch'ing it: it submits and exits, and its jobs
# are what need the GPU.
############################### CONFIG ###############################
DATASET="CARE_YTB"   # dataset dir under data/
RUN="1"                   # output subdir per clip ("" = clip dir itself)

# Fresh clips have nothing but frames/, so everything runs by default. Override
# any of these in the environment and they pass straight through to each job.
export RUN_STAGE1_MASKS="${RUN_STAGE1_MASKS:-1}"
export RUN_STAGE1B_LANES="${RUN_STAGE1B_LANES:-1}"
export RUN_STAGE2_DEPTH="${RUN_STAGE2_DEPTH:-1}"
export RUN_STAGE3_LIFT="${RUN_STAGE3_LIFT:-1}"
export RUN_STAGE4_VO="${RUN_STAGE4_VO:-1}"
export EXPORT_NAVSIM="${EXPORT_NAVSIM:-1}"
export VO_METHOD="${VO_METHOD:-openvo}"
export SOURCE_HZ="${SOURCE_HZ:-2}"   # must match the --hz process_ytb.py extracted at
export KEEP_DEPTH="${KEEP_DEPTH:-1}"
export SPLIT="${SPLIT:-video}"

# A clip is considered done when this exists under its output dir. Used only to
# skip clips on a re-run; FORCE=1 ignores it.
DONE_MARKER="boxes_3d.json"
######################################################################

set -euo pipefail

BASE=/fs/nexus-projects/sim2real/aliu/DrivoR
# Absolute, not relative to $BASH_SOURCE: sbatch copies a submitted script into
# the node's spool directory, so a sibling path resolved from $BASH_SOURCE would
# point at a directory holding nothing but this file. This script only submits --
# it wants no GPU and finishes in a second -- so run it directly. It is written
# to survive being sbatch'd anyway.
RENDER="$BASE/scripts/vis3d/run_render_vis3d.sh"
DATA_DIR="$BASE/data/$DATASET"

[ -d "$DATA_DIR" ] || { echo "No such dataset directory: $DATA_DIR" >&2; exit 1; }
[ -f "$RENDER" ] || { echo "No such render script: $RENDER" >&2; exit 1; }

# Clips named on the command line, else every subdirectory of the dataset.
if [ "$#" -gt 0 ]; then
    CLIPS=("$@")
else
    CLIPS=()
    for d in "$DATA_DIR"/*/; do
        [ -d "$d" ] || continue      # no match: the glob stays literal
        CLIPS+=("$(basename "$d")")
    done
fi
[ "${#CLIPS[@]}" -gt 0 ] || { echo "No clips found in $DATA_DIR" >&2; exit 1; }

export DATASET RUN

submitted=0
skipped=0
for VIDEO in "${CLIPS[@]}"; do
    clip_dir="$DATA_DIR/$VIDEO"
    out_dir="$clip_dir${RUN:+/$RUN}"

    # Frames are the pipeline's only input; a clip that was downloaded but never
    # run through process_ytb.py would otherwise fail deep inside stage 1.
    if [ ! -d "$clip_dir/frames" ] || [ -z "$(ls -A "$clip_dir/frames" 2>/dev/null)" ]; then
        echo "skip $VIDEO: no frames in $clip_dir/frames (run process_ytb.py first)"
        skipped=$((skipped + 1))
        continue
    fi
    if [ "${FORCE:-0}" != 1 ] && [ -e "$out_dir/$DONE_MARKER" ]; then
        echo "skip $VIDEO: $out_dir/$DONE_MARKER exists (FORCE=1 to re-run)"
        skipped=$((skipped + 1))
        continue
    fi

    export VIDEO
    if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "would submit: VIDEO=$VIDEO DATASET=$DATASET RUN=$RUN $RENDER"
    elif [ "${LOCAL:-0}" = 1 ]; then
        echo "=== $VIDEO (local) ==="
        bash "$RENDER"
    else
        # --export=ALL hands the job the config above; --job-name feeds the %x in
        # the render script's own --output, so each clip gets its own log file.
        sbatch --job-name="vis3d_${DATASET}_${VIDEO}" --export=ALL "$RENDER"
    fi
    submitted=$((submitted + 1))
done

echo "$submitted clip(s) started, $skipped skipped."
