# vis3d

Turns a driving video into 3D boxes, lane dividers and traffic-light states,
rasterized back over the frames.

Home directory example:

```bash
BASE=/fs/nexus-projects/sim2real/aliu/DrivoR
```

## Setup

```bash
conda create -n vis3d python=3.11
conda activate vis3d
conda install -c conda-forge ffmpeg
pip install -r $BASE/scripts/vis3d/requirements.txt
```

Clone Grounded-Segment-Anything (the detector) and fetch the SAM
checkpoint (2.4 GB):

```bash
cd $BASE/vis3d
git clone https://github.com/IDEA-Research/Grounded-Segment-Anything.git
cd Grounded-Segment-Anything && git checkout 126abe6
curl -L -o sam_vit_h_4b8939.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

GroundingDINO's own checkpoint is pulled from HuggingFace on first run.
`run_render_vis3d.sh` builds the CUDA extension itself, so nothing to do by hand.

Re-download `yolopv2.pt` if missing:

```bash
curl -L -o $BASE/weights/yolopv2.pt \
  https://github.com/CAIC-AD/YOLOPv2/releases/download/V0.0.1/yolopv2.pt
```

## 1. Ingest a clip

Set `NAME` and `YTB_LINK` in `process_ytb.sh`, then:

```bash
bash $BASE/scripts/vis3d/process_ytb.sh
```

Writes `data/YTB/<clip>/<clip>.mp4` and `frames/000000.jpg …` at 10 Hz.

### Cookies

If yt-dlp fails with `Sign in to confirm you're not a bot` or a 403, refresh
`scripts/vis3d/cookies.txt`:

1. Install a cookie exporter — e.g. **Get cookies.txt LOCALLY**
   (Chrome Web Store), which writes Netscape-format files.
2. Open `youtube.com` in Chrome, signed in.
3. Click the extension → **Export** / **Copy**.
4. Paste into `$BASE/scripts/vis3d/cookies.txt`

## 2. First pass

Set the CONFIG block in `run_render_vis3d.sh`:

```bash
VIDEO="beepbeep"
RUN="1"                  # output subdir; "" = clip dir itself
RUN_STAGE1_MASKS=1       # object masks   -> mask_results_preds.json
RUN_STAGE1B_LANES=1      # lane dividers  -> lane_masks/
RUN_STAGE2_DEPTH=1       # point maps     -> samples-pseudodepth/
RUN_STAGE3_LIFT=1        # lift + raster  -> boxes_3d.json, vis3d/, vis3d_overlay/
RUN_STAGE4_VO=1          # ego motion     -> ego_poses.txt, ego_trajectory.png
EXPORT_NAVSIM=1          # navsim log     -> navsim_logs/, sensor_blobs/
LANE_THRESHOLD=0.5       # lane-line probability cut
```

One script runs the whole pipeline: stages 1-3 render the clip, stage 4
estimates the ego trajectory, and the export writes the navsim-format log from
both. Every part is independently switchable, so a later pass can re-run just
the half it needs.

```bash
sbatch $BASE/scripts/vis3d/run_render_vis3d.sh
```

## 3. Re-render on CPU

Reuse the first pass and re-run only lift + rasterize:

```bash
RUN="2"
RUN_STAGE1_MASKS=0
RUN_STAGE1B_LANES=0
RUN_STAGE2_DEPTH=0
RUN_STAGE3_LIFT=1        # the one stage being re-run
RUN_STAGE4_VO=0
EXPORT_NAVSIM=0
REUSE_MASKS_FROM="1"     # "" = borrow from the clip dir
REUSE_LANES_FROM="1"
REUSE_DEPTH_FROM="1"
OVERLAY_ALPHA=0.6        # raster opacity, free to re-tune
```

```bash
sbatch -J <job_name> $BASE/scripts/vis3d/run_render_vis3d.sh
```

Reused artifacts are symlinked in. Never enable a stage whose output is linked —
writes follow symlinks into the run you borrowed from.

A `REUSE_*_FROM` left `""` while the artifact already sits in this run's own
directory is a no-op, not an error: that is the shape of re-running only the
ego-motion half over a render that already landed here.

## 3b. Ego motion only

Once the render half is done, the trajectory and the log can be redone alone —
re-tuning `VO_METHOD`, or picking the export back up after a failed VO run:

```bash
RUN_STAGE1_MASKS=0
RUN_STAGE1B_LANES=0
RUN_STAGE2_DEPTH=0
RUN_STAGE3_LIFT=0
RUN_STAGE4_VO=1
VO_METHOD="openvo"       # pointcloud (CPU, metric) | openvo (GPU, learned)
EXPORT_NAVSIM=1
SOURCE_HZ=2              # must match process_ytb.py --hz
```

`ego_trajectory.png` is written on every VO run and is the check worth making:
a trajectory can look healthy on average speed while its path is a random walk.

## 4. Frames to video

Set `frame_dir`, `output_name`, `fps` at the top of `frames_to_video.py`:

```bash
python $BASE/scripts/vis3d/frames_to_video.py
```

Writes an H.264 mp4 into `scripts/vis3d/videos/`.

## Example data layout

`data/YTB/beepbeep/`

```
beepbeep/
├── beepbeep.mp4                     # as downloaded
├── frames/                          # 163 × 000000.jpg …
├── mask_results_preds.json          # clip-level run (RUN="")
├── boxes_3d.json
├── 1/                               # RUN="1"
│   ├── mask_results_preds.json      # stage 1
│   ├── vis/                         # stage 1, --save_vis: 163 annotated jpgs
│   ├── lane_masks/                  # stage 1b: 163 × 000000.png
│   ├── samples-pseudodepth/         # stage 2: 163 × {000000.xyz.npy, 000000.K.npy}
│   ├── boxes_3d.json                # stage 3
│   ├── vis3d/                       # stage 3: 163 rasterized jpgs
│   ├── vis3d_overlay/               # stage 3: 163 raster-over-frame jpgs
│   ├── ego_poses.txt                # stage 4
│   ├── ego_trajectory.png           # stage 4: the sanity plot
│   ├── navsim_logs/                 # export: <split>/<clip>.pkl
│   └── sensor_blobs/                # export: CAM_F0 links into vis3d/
└── 2/                               # RUN="2", reusing run 1
    ├── mask_results_preds.json -> ../1/mask_results_preds.json
    ├── lane_masks -> ../1/lane_masks
    ├── samples-pseudodepth -> ../1/samples-pseudodepth
    ├── boxes_3d.json
    ├── vis3d/
    └── vis3d_overlay/
```

## OpenVO

WIP - ignore for now
