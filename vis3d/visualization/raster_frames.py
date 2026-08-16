"""
Thin sibling of raster.py for nightcrash-style footage: raster.py's
build_scenario_dict/render_rasterized_view assume a navsim Scene/Frame
carrying real ego pose, camera calibration, and an HD map -- none of which
exist for raw video frames -- and it imports ScenarioRenderer from the
installed navsim package (so it runs in the navsim/DrivoR env). This instead
draws lift_frames_to_3d.py's boxes_3d.json with renderer.py's cuboid
rasterizer directly, so it has no navsim dependency and can run in the same
env as infer_frames.py/lift_frames_to_3d.py (zs3d).

It deliberately does *not* go through ScenarioRenderer. That class renders
through navsim's fixed CAM_F0 rig (fx=fy=1545 on a 1920x1120 canvas, plus a
hardcoded 2 m back / 0.8 m up shift of the camera in observe()), which has
nothing to do with the camera UniDepth's point map -- and therefore every
lifted box -- is expressed in. Rendering through it put boxes hundreds of
pixels off their own masks, worst for near objects where the translation is
a large fraction of the depth; the closest car in a frame typically ended up
dragged off the bottom edge entirely. So the camera comes from boxes_3d.json's
per-frame "camera" entry instead, and the canvas is the frame's own size.
Ego is still assumed stationary at the origin facing forward every frame (no
IMU/steering data to do better). The map features that do have a source here
are detected per frame rather than queried: traffic lights come from the object
detector (carrying a measured position and a state read off the frame's own
pixels, where the navsim path places them at a fixed height over their lane
connector), and lane markings from detect_lanes.py, lifted onto a fitted ground
plane by lanes.py. Crosswalks, walkways and road boundaries still have none.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from renderer import (COLOR_TABLE, draw_cuboids_with_occlusion, draw_polyline_depth,
                      draw_traffic_light, save_as_video)

ROOT = Path(__file__).resolve().parents[1]


def render_frame(boxes, camera, traffic_lights=(), lanes=()) -> np.ndarray:
    """Rasterizes `boxes`, `traffic_lights` and `lanes` (all ego frame) onto a
    black canvas through `camera`, boxes_3d.json's per-frame camera entry.

    Returns RGB: draw_cuboids_with_occlusion's base_face_colors are RGB triples
    (they are the #F72585..#3A0CA3 palette, whatever its "BGR 格式" comment
    says) handed straight to cv2.fillConvexPoly, so the canvas comes back with
    channels in RGB order and callers must swap before cv2.imwrite. The
    traffic-light colours are COLOR_TABLE's, which are RGB as well.
    """
    height, width = camera["image_hw"]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    ego_to_camera = np.asarray(camera["ego_to_camera"], dtype=np.float64)
    intrinsics = np.asarray(camera["intrinsics"], dtype=np.float64)

    # Lights, then map, then boxes -- the same order ScenarioRenderer.observe
    # draws them in, so a vehicle occludes the lane markings and lights behind it.
    for light in traffic_lights:
        draw_traffic_light(canvas, light["position"], ego_to_camera, intrinsics,
                           light["state"])
    for lane in lanes:
        draw_polyline_depth(canvas, np.asarray(lane, dtype=np.float32), ego_to_camera,
                            intrinsics, COLOR_TABLE["lanelines"], radius=2)
    draw_cuboids_with_occlusion(
        canvas,
        np.array(boxes, dtype=np.float32).reshape(-1, 7),
        ego_to_camera,
        intrinsics,
    )
    return canvas


def overlay_on_frame(canvas_bgr: np.ndarray, frame_bgr: np.ndarray, alpha: float) -> np.ndarray:
    """Alpha-blends canvas_bgr (boxes rasterized on a black background, see
    render_frame) onto frame_bgr, touching only the pixels the renderer
    actually drew -- everywhere else canvas is pure black (its initial
    np.zeros canvas), so blending unconditionally would darken the whole frame
    instead of just the boxes.

    The canvas is rendered at the point map's resolution, which is the frame's
    own resolution for this pipeline; the resize is a guard for frames that
    were downscaled before UniDepth ran, not an expected path (resampling a
    rasterized overlay costs alignment, so it should not be relied on).
    """
    if canvas_bgr.shape[:2] != frame_bgr.shape[:2]:
        canvas_bgr = cv2.resize(
            canvas_bgr, (frame_bgr.shape[1], frame_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask = np.any(canvas_bgr != 0, axis=2)
    blended = cv2.addWeighted(canvas_bgr, alpha, frame_bgr, 1 - alpha, 0)
    out = frame_bgr.copy()
    out[mask] = blended[mask]
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Rasterize lift_frames_to_3d.py's 3D boxes onto nightcrash-style frames.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory containing boxes_3d.json (from lift_frames_to_3d.py); vis3d/ (and vis3d_overlay/, video) written here.")
    parser.add_argument("--frames_dir", type=str, default=None,
                        help="Directory of original frame images (e.g. infer_frames.py's --frames_dir). "
                             "If given, also writes vis3d_overlay/: each frame with its rasterized boxes "
                             "alpha-blended on top.")
    parser.add_argument("--overlay_alpha", type=float, default=0.6,
                        help="Opacity of the rasterized boxes in vis3d_overlay/ (0=invisible, 1=opaque).")
    parser.add_argument("--save_video", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    frames_dir = Path(args.frames_dir).resolve() if args.frames_dir else None

    with open(output_dir / "boxes_3d.json") as f:
        boxes_by_frame = json.load(f)

    vis_dir = output_dir / "vis3d"
    vis_dir.mkdir(parents=True, exist_ok=True)
    if frames_dir is not None:
        overlay_dir = output_dir / "vis3d_overlay"
        overlay_dir.mkdir(parents=True, exist_ok=True)

    frame_images = []
    for frame in sorted(boxes_by_frame):
        entry = boxes_by_frame[frame]
        # .get(): boxes_3d.json files written before traffic lights and lanes
        # were lifted carry boxes only, and still render fine.
        traffic_lights = entry.get("traffic_lights", [])
        lanes = entry.get("lanes", [])
        if not entry["boxes"] and not traffic_lights and not lanes:
            continue
        if "camera" not in entry:
            raise KeyError(
                f"{output_dir / 'boxes_3d.json'} has no per-frame 'camera' entry. Re-run "
                "lift_frames_to_3d.py: without it there is no way to render these boxes "
                "through the camera they were fit in (see this module's docstring).")
        canvas = render_frame(entry["boxes"], entry["camera"], traffic_lights, lanes)
        canvas_bgr = canvas[:, :, ::-1]
        cv2.imwrite(str(vis_dir / frame), canvas_bgr)
        if args.save_video:
            frame_images.append({"CAM_F0": canvas})  # save_as_video swaps on write

        if frames_dir is not None:
            frame_bgr = cv2.imread(str(frames_dir / frame))
            if frame_bgr is None:
                print(f"Warning: {frames_dir / frame} not found, skipping overlay for {frame}")
            else:
                overlay = overlay_on_frame(canvas_bgr, frame_bgr, args.overlay_alpha)
                cv2.imwrite(str(overlay_dir / frame), overlay)

    print(f"Saved {len(list(vis_dir.iterdir()))} rendered frames to {vis_dir}")
    if frames_dir is not None:
        print(f"Saved {len(list(overlay_dir.iterdir()))} overlay frames to {overlay_dir}")

    if args.save_video and frame_images:
        save_as_video(frame_images, str(output_dir / "boxes_3d.mp4"))


if __name__ == "__main__":
    main()
