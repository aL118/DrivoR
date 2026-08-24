BASE="/fs/nexus-projects/sim2real/aliu/DrivoR"

NAME="beepbeep"
VIDEO_DIR="$BASE/data/YTB/$NAME"
HZ=2

# LINK="https://packaged-media.redd.it/yh8ropbck35g1/pb/m2-res_1080p.mp4?m=DASHPlaylist.mpd&c=wh_ben_en&var=sgpssan&v=1&e=1786921200&s=82c657c9eb0cfe5e49d884df44fe0604f81e9f48"
# curl -L -A "Mozilla/5.0" -o $VIDEO_DIR/$NAME.mp4 $LINK

# YTB_LINK="https://www.youtube.com/watch?v=xH7rdDlcVQg&t=49s"
# COOKIES="$BASE/scripts/vis3d/cookies.txt"
# yt-dlp --cookies "$COOKIES" --js-runtimes node --remote-components ejs:github -f "bv*[ext=mp4][vcodec^=avc1]" -o $VIDEO_DIR/$NAME.mp4 $YTB_LINK

python $BASE/vis3d/process_ytb.py \
--video $VIDEO_DIR/$NAME.mp4 \
--save-dir $VIDEO_DIR/frames \
--hz $HZ