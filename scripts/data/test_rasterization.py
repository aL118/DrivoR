#!/usr/bin/env python
"""
Render the 3D-rasterized view (map lanes/crosswalks/traffic-lights + boxes,
drawn via navsim.visualization.renderer.ScenarioRenderer) alongside the real
camera image, for real scenes from DrivoR's navsim-format dataset.

Same approach as RAP's scripts/evaluation/visualize_3d_rasterization.py: reads
scenes through the navsim SceneLoader/Scene API, and rasterizes each one via
navsim.visualization.raster.render_rasterized_view (map features + traffic
lights re-derived live from Scene.map_api).

Usage:
    python scripts/data/test_rasterization.py
"""
import os
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Dataset root: expects INPUT/navsim_logs/<SPLIT>, INPUT/mini_sensor_blobs/<SPLIT>,
# and INPUT/maps (mini split layout; point at a different root/split for trainval etc.)
INPUT = "/fs/nexus-projects/sim2real/aliu/navsim/dataset"
OUTPUT = "/fs/nexus-projects/sim2real/aliu/DrivoR/scripts/data/rasterized_images"

# navsim.common.dataclasses reads NUPLAN_MAPS_ROOT as a module-level constant at
# import time, so it must be set (as an env var) before that import happens --
# default it here rather than requiring every caller to export it themselves.
os.environ.setdefault("NUPLAN_MAPS_ROOT", str(Path(INPUT) / "maps"))

from navsim.common.dataclasses import SceneFilter, SensorConfig  # noqa: E402
from navsim.common.dataloader import SceneLoader  # noqa: E402
from navsim.visualization.raster import render_rasterized_view  # noqa: E402

SPLIT = "mini"
CAMERA = "cam_f0"

# filter_scenes() (navsim/common/dataloader.py) always unpickles every log file
# in the split to build its token index -- max_scenes only stops it once enough
# matches are found, it doesn't skip files up front. For the mini split (64
# logs) that's normally a few seconds, but on a cold/loaded NFS mount it can
# feel like a hang. Set TOKEN to target one known scene (skips straight past
# the "N matches found" scan) and, if you know it, LOG_NAME to also skip
# unpickling every other log file -- this makes loading near-instant.
TOKEN = "1a11259978a256cd"  # None = fall back to scanning for NUM_SCENES scenes
LOG_NAME = "2021.05.12.22.00.38_veh-35_01008_01518"  # None = scan all logs for TOKEN
NUM_SCENES = 5  # only used when TOKEN is None; how many scenes to render (None = every scene in the split)


def _camera_only_sensor_config() -> SensorConfig:
    """Only camera images are needed to draw the comparison; skip lidar."""
    cfg = SensorConfig.build_all_sensors()
    cfg.lidar_pc = False
    return cfg


def main():
    navsim_log_path = Path(INPUT) / "navsim_logs" / SPLIT
    sensor_blobs_path = Path(INPUT) / "mini_sensor_blobs" / SPLIT

    if TOKEN is not None:
        scene_filter = SceneFilter(
            num_history_frames=1,
            num_future_frames=0,
            has_route=False,
            tokens=[TOKEN],
            log_names=[LOG_NAME] if LOG_NAME is not None else None,
            max_scenes=1,
        )
    else:
        scene_filter = SceneFilter(
            num_history_frames=1, num_future_frames=0, has_route=False, max_scenes=NUM_SCENES
        )
    scene_loader = SceneLoader(
        data_path=navsim_log_path,
        sensor_blobs_path=sensor_blobs_path,
        scene_filter=scene_filter,
        sensor_config=_camera_only_sensor_config(),
    )
    assert len(scene_loader.tokens) > 0, f"No scenes found under {navsim_log_path}"

    output_dir = Path(OUTPUT)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for token in scene_loader.tokens:
        scene = scene_loader.get_scene_from_token(token)
        frame = scene.frames[-1]

        real_camera = getattr(frame.cameras, CAMERA)
        if real_camera.image is None:
            print(f"Skipping {token}: no real {CAMERA} image on disk")
            continue

        rasterized = render_rasterized_view(scene, frame, CAMERA)

        Image.fromarray(real_camera.image).save(output_dir / f"{token}_{CAMERA}_real.png")
        Image.fromarray(rasterized).save(output_dir / f"{token}_{CAMERA}_rasterized.png")
        saved += 1
        print(f"Saved {token}")

    print(f"Saved {saved} real/rasterized pairs to {output_dir}")


if __name__ == "__main__":
    main()
