# vis3d

Turns a driving video into 3D boxes, lane dividers and traffic-light states,
rasterized back over the frames.

Home directory example:

```bash
BASE=/fs/nexus-projects/sim2real/aliu/DrivoR
```

## Setup

All four stages run in **one conda env, `vis3d`** (py3.11 / torch 2.2.0 /
cu121). That is what the pins and comments in `requirements.txt` exist to hold
together: stage 1 (GroundingDINO) used to need its own py3.8 / torch-1.12 env,
stage 2 (UniDepth) a `unidepth` env, stage 4 (OpenVO) a py3.9 / torch-2.0.1
one, and the stage-4 plot borrowed `drivoR`. Each note below is what it took to
bring one of those onto the shared floor. `run_render_vis3d.sh` activates
`vis3d` itself, so no stage needs a per-stage activation and nothing here
switches envs mid-pipeline.

Four things `pip install -r requirements.txt` does *not* cover, each with its
own step below: the Grounded-Segment-Anything checkout and its patch, UniDepth
(installed `--no-deps`), OpenVO's two source builds, and the checkpoints.

### 1. The env

```bash
conda create -n vis3d python=3.11
conda activate vis3d
conda install -c conda-forge ffmpeg     # yt-dlp's muxer and frames_to_video.py
pip install -r $BASE/scripts/vis3d/requirements.txt
```

`requirements.txt` carries the reasoning for every pin that is not simply
"latest" -- read it before bumping anything, particularly torch, numpy,
xformers, transformers and timm, which are load-bearing for one stage each.

### 2. Stage 1: Grounded-Segment-Anything

Clone the detector and fetch the SAM checkpoint (2.4 GB):

```bash
cd $BASE/vis3d
git clone https://github.com/IDEA-Research/Grounded-Segment-Anything.git
cd Grounded-Segment-Anything && git checkout 126abe6
curl -L -o sam_vit_h_4b8939.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
git apply $BASE/scripts/vis3d/groundingdino-no-cuda-op.patch
```

That last patch is required, not optional -- see below. It is a two-hunk edit to
`ms_deform_attn.py` and re-cloning without it puts stage 1 back on a torch the
rest of this env cannot have.

Nothing needs compiling. GroundingDINO's `_C` CUDA op is not built -- its
source includes `<THC/THCAtomics.cuh>`, a header PyTorch deleted after 1.12, so
it cannot compile against a modern torch. Upstream's `ms_deform_attn.py` still
dispatches to that op whenever a CUDA tensor shows up, which raises a
`NameError` once the import has failed, so `groundingdino-no-cuda-op.patch`
makes the dispatch conditional on the op actually being present. It then falls
back to GroundingDINO's own pure-PyTorch deformable attention, which still runs
on the GPU and reproduces the compiled op's boxes and scores to six decimals.
That fallback is what lets stage 1 share this env rather than needing the old
py3.8/torch-1.12 one.

### 3. Stage 2: UniDepth

Install it separately, with `--no-deps`:

```bash
pip install --no-deps \
  "unidepth @ git+https://github.com/lpiccinelli-eth/UniDepth.git@9d74fd906ca11cf055a83473607cb43330f0ac6c"
```

`--no-deps` is not an optimisation. UniDepth's `setup.py` declares an entire
`pip freeze` as `install_requires` -- `botocore==1.34.54`, `black`, `flake8`,
`torch==2.2.0`, `certifi==2022.12.7` and forty more -- most of which the code
never imports. Its real imports are already in `requirements.txt`. Expect
`pip check` to keep reporting those undeclared pins afterwards; that is the
known, intended state of this env.

### 4. Stage 4: OpenVO

OpenVO is vendored under `vis3d/openvo/`. Two of its dependencies are source
builds -- the only compilation in this setup:

```bash
# pytorch3d -- CPU-only is enough; only pytorch3d.transforms is used, and that
# is pure torch. FORCE_CUDA=0 keeps the build to a few minutes.
FORCE_CUDA=0 pip install --no-build-isolation \
  "git+https://github.com/facebookresearch/pytorch3d.git@V0.7.8"

# the correlation CUDA extension, rebuilt against this env's torch
cd $BASE/vis3d/openvo/model/correlation_package
git apply $BASE/scripts/vis3d/openvo-correlation-cxx17.patch   # c++14 -> c++17
CUDA_HOME=/opt/common/cuda/cuda-12.1.1 PATH=$CUDA_HOME/bin:$PATH \
  pip install --no-build-isolation .
```

The extension used to ship as a `cpython-39` `.so`, which is what kept stage 4
in its own py3.9 / torch-2.0.1 env. The CUDA source needed no changes at all --
only the `-std=c++14` flag in `setup.py`, which torch >= 2.1 headers reject
outright. Use a `CUDA_HOME` matching torch's build (cu121 here); building needs
nvcc but not a GPU.

Stage 4 is only reached with `RUN_STAGE4_VO=1` and `VO_METHOD="openvo"`; the
`pointcloud` method needs neither build, so both steps here can be skipped if
ego motion is never run through the learned model.

### 5. Checkpoints

| file | stage | how |
| --- | --- | --- |
| `vis3d/Grounded-Segment-Anything/sam_vit_h_4b8939.pth` | 1 | the `curl` in step 2 |
| GroundingDINO `.pth` | 1 | pulled from HuggingFace on first run |
| `weights/yolopv2.pt` | 1b | the `curl` below |

```bash
curl -L -o $BASE/weights/yolopv2.pt \
  https://github.com/CAIC-AD/YOLOPv2/releases/download/V0.0.1/yolopv2.pt
```

### Verifying the env

```bash
conda activate vis3d
cd $BASE/vis3d                       # the GSA paths below are cwd-relative

python -c "import torch, xformers, timm, unidepth; print(torch.__version__)"
python -c "import sys; sys.path += ['Grounded-Segment-Anything',
                                    'Grounded-Segment-Anything/GroundingDINO']
from GroundingDINO.groundingdino.models import build_model; print('stage 1 ok')"
python -c "import pytorch3d.transforms, correlation_cuda; print('stage 4 ok')"
```

Expected: `2.2.0+cu121`, then both `ok` lines. Stage 1 also prints
`groundingdino._C not available; using the pure-PyTorch multi-scale deformable
attention` -- that warning is the patch working, not a problem. None of this
needs a GPU, so it runs on the login node.

A clean import of all of them from one interpreter is the property this env
exists to have.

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

Every CONFIG entry above also reads from the environment, which is what lets a
whole dataset be run without editing the file. `run_render_dataset.sh` submits
one job per clip in `data/$DATASET` -- separate jobs rather than a loop inside
one, so a clip that fails takes only itself down:

```bash
DATASET=CARE_YTB $BASE/scripts/vis3d/run_render_dataset.sh          # all clips
DATASET=CARE_YTB $BASE/scripts/vis3d/run_render_dataset.sh blocker  # named clips
DRY_RUN=1 ... run_render_dataset.sh    # print the sbatch lines, submit nothing
LOCAL=1 ...    run_render_dataset.sh   # run here instead of submitting
FORCE=1 ...    run_render_dataset.sh   # re-run clips that already have boxes_3d.json
```

Clips whose `RUN` dir already holds `boxes_3d.json`, and clips with no
`frames/`, are skipped rather than re-run, so the same command can be issued
again after adding a clip to the dataset.

## 3. Re-render on CPU

`rerun_vis3d.sh` is the short way to do this: set `DATASET`/`VIDEO`/`RUN` and
the six stage flags at the top of the file, run it directly, and it submits the
job. Everything else still comes from `run_render_vis3d.sh`'s CONFIG block.

```bash
./rerun_vis3d.sh
```

The flags reach the job through `sbatch --export=ALL,VAR=...` rather than a
`VAR=... sbatch` prefix, so an assignment cannot go missing on the way and
leave a stage running against the default run directory.

Or set the flags in `run_render_vis3d.sh` directly:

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
