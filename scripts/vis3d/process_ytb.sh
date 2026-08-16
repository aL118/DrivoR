BASE="/fs/nexus-projects/sim2real/aliu/DrivoR"

YTB_LINK="https://www.youtube.com/watch?v=wpP-69-JrRs&t=15s"
NAME="beepbeep"
VIDEO_DIR="$BASE/data/YTB/$NAME"

COOKIES="$BASE/scripts/vis3d/cookies.txt"

yt-dlp --cookies "$COOKIES" --js-runtimes node --remote-components ejs:github -f "bv*[ext=mp4][vcodec^=avc1]" -o $VIDEO_DIR/$NAME.mp4 $YTB_LINK

python $BASE/vis3d/process_ytb.py \
--video $VIDEO_DIR/$NAME.mp4 \
--save-dir $VIDEO_DIR/frames