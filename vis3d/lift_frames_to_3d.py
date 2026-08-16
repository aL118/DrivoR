"""
Lifts infer_frames.py's 2D mask detections into 3D oriented boxes usable by
visualization/raster_frames.py, by backprojecting each mask's pixels through
the cached UniDepth point map (see infer_unidepth_on_frames.py) and fitting a
ground-plane-constrained oriented box to the resulting point cloud.

Unlike the nuScenes pipeline there is no ego pose, camera calibration, or
multi-camera aggregation for nightcrash footage, so this skips straight from
UniDepth's per-pixel camera-frame point map to a mask-restricted point cloud
-- the map is already pixel-aligned to the mask, so unlike
load_pseudolidar_nuscenes.py's reprojection (needed only because its points
get round-tripped through a multi-camera "global frame" aggregation first)
there's no intrinsics-based reprojection step here. Points are axis-remapped
from camera convention (x-right, y-down, z-forward) to ego convention
(x-forward, y-left, z-up) before fitting, since the box format
[x, y, z, l, w, h, heading] assumes z is vertical.

Each frame's entry also carries the camera the boxes were fit through (see
_camera_intrinsics), so raster_frames.py can render them back through the
*same* camera. Rendering through a different one (e.g. navsim's fixed CAM_F0
rig) puts the boxes nowhere near the masks they came from -- the error is
worst for near objects, where a sub-metre camera translation is a large
fraction of the object's depth.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[0]

# Approximate dashcam mount height above the ground, in metres. There's no
# real calibration for nightcrash footage to do better than a constant here.
# Note this is purely a choice of where to put the ego frame's origin: the
# rendered overlay is invariant to it, because raster_frames.py places its
# camera at the matching height (see _ego_to_camera_transform).
CAMERA_HEIGHT = 1.5

# Need more than this many pixels-with-depth in a mask before attempting to
# fit a box -- mirrors load_pseudolidar_nuscenes.py's `shape[1] <= 3` guard.
MIN_MASK_POINTS = 6

# Half-width of the depth band kept around a mask's median depth, as a
# fraction of that median. Monocular depth is least reliable near object
# boundaries, where it ramps smoothly onto the background -- there is no gap
# to cluster on, so gap/DBSCAN-style rejection does not catch it, and a MAD
# threshold is defeated by the outliers inflating the MAD itself (observed on
# this footage: a mask whose own MAD was 4.7 m, so a 3.5x-MAD cut kept points
# spanning 6-27 m and fitted a 21 m "car"). The band is relative, not
# absolute, because monocular depth error scales with depth.
DEPTH_BAND_FRAC = 0.25

# Mask erosion before sampling points, as a fraction of the mask's smaller
# bbox side. The outermost ring of a segmentation mask is where the depth map
# interpolates between object and background, so those pixels contribute
# points strung out along the viewing ray. Skipped if it would leave too few
# points (thin/distant masks).
MASK_EROSION_FRAC = 0.06

# Percentile used for the box's extents along each fitted axis (so the box
# spans PCTL..100-PCTL rather than min..max). Shaves the residual stragglers
# that survive the depth band without needing a second clustering pass.
EXTENT_PERCENTILE = 2.0


def _camera_to_ego(points_cam: np.ndarray) -> np.ndarray:
    """points_cam: (3, N) camera convention (x-right, y-down, z-forward).
    Returns (3, N) ego convention (x-forward, y-left, z-up)."""
    x_cam, y_cam, z_cam = points_cam
    return np.stack([z_cam, -x_cam, CAMERA_HEIGHT - y_cam], axis=0)


def _ego_to_camera_transform() -> np.ndarray:
    """The 4x4 inverse of _camera_to_ego, for raster_frames.py to render with."""
    transform = np.eye(4)
    transform[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
    transform[:3, 3] = [0, CAMERA_HEIGHT, 0]
    return transform


def _intrinsics_from_point_map(xyz: np.ndarray) -> np.ndarray:
    """Recovers the pinhole intrinsics UniDepth used, from the point map itself.

    UniDepth builds `points` as x = (u - cx) * z / fx (and likewise for y/v),
    so a least-squares fit of x/z against u recovers fx and cx exactly (the
    residual on this footage is ~1e-4 px). Doing it this way means the
    intrinsics are guaranteed consistent with the very points being lifted,
    and works on point maps cached before infer_unidepth_on_frames.py started
    saving intrinsics alongside them.
    """
    x, y, z = xyz
    height, width = xyz.shape[1:]
    valid = z > 1e-3
    u = np.broadcast_to(np.arange(width, dtype=np.float64), (height, width))[valid]
    v = np.broadcast_to(np.arange(height, dtype=np.float64)[:, None], (height, width))[valid]

    def fit(pixel, ratio):
        slope, intercept = np.linalg.lstsq(
            np.stack([pixel, np.ones_like(pixel)], axis=1), ratio, rcond=None)[0]
        return 1.0 / slope, -intercept / slope

    fx, cx = fit(u, (x / z)[valid])
    fy, cy = fit(v, (y / z)[valid])
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def _camera_intrinsics(xyz: np.ndarray, k_path: Path) -> np.ndarray:
    """UniDepth's own predicted intrinsics if cached and consistent with the
    point map, else the ones recovered from the point map."""
    recovered = _intrinsics_from_point_map(xyz)
    if not k_path.exists():
        return recovered
    saved = np.load(k_path).reshape(3, 3)
    # Guards against a saved K that belongs to a different resolution than the
    # point map (UniDepth resizes internally), which would silently misplace
    # every box rather than fail.
    if np.allclose(saved, recovered, rtol=1e-2, atol=1e-2):
        return saved
    print(f"Warning: {k_path.name} disagrees with its point map "
          f"(fx {saved[0, 0]:.1f} vs {recovered[0, 0]:.1f}); using the recovered intrinsics.")
    return recovered


def _erode_mask(mask_array: np.ndarray) -> np.ndarray:
    """Shrinks the mask away from its boundary, where depth bleeds onto the
    background. No-op if the mask is too small to survive it."""
    rows, cols = np.nonzero(mask_array)
    side = min(cols.max() - cols.min(), rows.max() - rows.min()) + 1
    radius = int(round(MASK_EROSION_FRAC * side / 2))
    if radius < 1:
        return mask_array
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    eroded = cv2.erode(mask_array.astype(np.uint8), kernel).astype(bool)
    return eroded if eroded.sum() >= MIN_MASK_POINTS else mask_array


def _reject_depth_outliers(points_cam: np.ndarray) -> np.ndarray:
    """Keeps points within DEPTH_BAND_FRAC of the mask's median depth."""
    # Non-positive depth is not a point at all (nothing projects from behind
    # the pinhole); dropping it first also keeps it out of the median, whose
    # sign the band below is relative to.
    points_cam = points_cam[:, points_cam[2] > 1e-3]
    if points_cam.shape[1] == 0:
        return points_cam
    z = points_cam[2]
    median = np.median(z)
    return points_cam[:, np.abs(z - median) <= DEPTH_BAND_FRAC * median]


def _fit_box(points_ego: np.ndarray):
    """points_ego: (3, N) points in ego convention. Returns [x,y,z,l,w,h,heading].

    Fits the heading in the ground plane only, by minimum-area rectangle
    (rotating calipers) over the points' (x, y) projection, and takes the
    height straight from the z extent. A free 3D fit (e.g. PCA over all three
    axes) cannot be used here: its axes are an arbitrary 3D frame, so neither
    the axis0/1/2 -> length/width/height labelling nor `atan2(R[1,0], R[0,0])`
    as a heading is meaningful unless one axis happens to come out vertical,
    and with monocular depth the dominant axis is reliably the viewing ray
    rather than the vehicle (observed: every box's heading within a few
    degrees of its own line of sight).
    """
    ground_xy = np.ascontiguousarray(points_ego[:2].T, dtype=np.float32)
    corners = cv2.boxPoints(cv2.minAreaRect(ground_xy))
    # Take the heading off the longer side rather than trusting minAreaRect's
    # angle convention (which differs across OpenCV versions); this also makes
    # length >= width by construction.
    edges = [corners[1] - corners[0], corners[2] - corners[1]]
    longer = max(edges, key=np.linalg.norm)
    heading = float(np.arctan2(longer[1], longer[0]))

    cos_h, sin_h = np.cos(heading), np.sin(heading)
    rotation = np.array([[cos_h, sin_h], [-sin_h, cos_h]])  # ground -> box axes
    local = rotation @ points_ego[:2]
    low = np.percentile(local, EXTENT_PERCENTILE, axis=1)
    high = np.percentile(local, 100.0 - EXTENT_PERCENTILE, axis=1)
    z_low, z_high = np.percentile(points_ego[2], [EXTENT_PERCENTILE, 100.0 - EXTENT_PERCENTILE])

    center_xy = rotation.T @ ((low + high) / 2.0)
    return [float(center_xy[0]), float(center_xy[1]), float((z_low + z_high) / 2.0),
            float(high[0] - low[0]), float(high[1] - low[1]), float(z_high - z_low),
            heading]


def lift_frames(masks_json, xyz_dir: Path) -> dict:
    boxes_by_frame = {}
    intrinsics_cache = {}
    skipped = 0

    for mask_dict in tqdm(masks_json):
        frame = mask_dict["frame"]
        xyz_path = xyz_dir / Path(frame).with_suffix(".xyz.npy").name
        if not xyz_path.exists():
            skipped += 1
            continue
        xyz = np.load(xyz_path)  # (3, H, W), camera frame

        mask_array = mask_utils.decode(mask_dict["mask"]).astype(bool)  # (H, W)
        if mask_array.shape != xyz.shape[1:]:
            mask_array = cv2.resize(
                mask_array.astype(np.uint8), (xyz.shape[2], xyz.shape[1]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        if mask_array.sum() < MIN_MASK_POINTS:
            skipped += 1
            continue

        points_cam = xyz[:, _erode_mask(mask_array)]  # (3, N)
        points_cam = _reject_depth_outliers(points_cam)
        if points_cam.shape[1] < MIN_MASK_POINTS:
            skipped += 1
            continue

        box = _fit_box(_camera_to_ego(points_cam))

        if frame not in intrinsics_cache:
            intrinsics_cache[frame] = _camera_intrinsics(
                xyz, xyz_path.with_name(xyz_path.name.replace(".xyz.npy", ".K.npy")))
        entry = boxes_by_frame.setdefault(frame, {
            "boxes": [], "names": [], "scores": [],
            "camera": {
                "intrinsics": intrinsics_cache[frame].tolist(),
                "ego_to_camera": _ego_to_camera_transform().tolist(),
                "image_hw": list(xyz.shape[1:]),
            },
        })
        entry["boxes"].append(box)
        entry["names"].append(mask_dict["category"])
        entry["scores"].append(mask_dict["score"])

    print(f"Lifted {sum(len(v['boxes']) for v in boxes_by_frame.values())} boxes "
          f"across {len(boxes_by_frame)} frames ({skipped} masks skipped).")
    return boxes_by_frame


def main():
    parser = argparse.ArgumentParser(
        description="Lift infer_frames.py's 2D mask detections into 3D boxes using cached UniDepth point maps.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory containing mask_results_preds.json and samples-pseudodepth/ "
                             "(from infer_frames.py and infer_unidepth_on_frames.py); boxes_3d.json is written here.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    with open(output_dir / "mask_results_preds.json") as f:
        masks_json = json.load(f)
    xyz_dir = output_dir / "samples-pseudodepth"

    boxes_by_frame = lift_frames(masks_json, xyz_dir)

    save_path = output_dir / "boxes_3d.json"
    with open(save_path, "w") as f:
        json.dump(boxes_by_frame, f, indent=2)
    print(f"Saved 3D boxes to {save_path}")


if __name__ == "__main__":
    main()
