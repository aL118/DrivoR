#!/usr/bin/env python3
"""Temporally smooths lift_frames_to_3d.py's boxes_3d.json.

Every frame is fit independently, so a parked car's box wanders by ~0.5 m and
breathes by ~10% in length from one frame to the next, and the rasterizer's
per-face palette makes that read as colour flicker: as the box tilts, the top
face (purple) grows or vanishes and the depth attenuation shifts.

Boxes carry no track ids, so this associates them across frames first (greedy
nearest-centroid within a class), then runs a Gaussian filter along time over
each track's centre, extent and heading.

Heading is smoothed on the doubled angle. `_fit_box` reads it off the longer
minAreaRect edge, which is only defined up to +-pi, so exp(2i*yaw) is the
quantity that is actually continuous; averaging raw yaw would drag a box
through a spurious half-turn whenever the representative flips.
"""
import argparse
import json
from pathlib import Path

import numpy as np

# boxes_3d.json rows: [x, y, z, l, w, h, yaw]
POS, DIM, YAW = slice(0, 3), slice(3, 6), 6


def gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def smooth_1d(values: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolves along axis 0, holding the end values constant outside the track.

    Edge padding rather than zero padding: a track's first and last samples are
    real measurements, and zero-padding would pull them toward the origin.
    """
    if len(values) == 1:
        return values.copy()
    pad = len(kernel) // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    out = np.empty_like(values, dtype=np.float64)
    for c in range(values.shape[1]):
        out[:, c] = np.convolve(padded[:, c], kernel, mode="valid")
    return out


def associate(frames, data, max_dist, max_gap):
    """Greedy nearest-centroid association within a class.

    Returns tracks: list of dicts {idx: [frame_index, ...], box: [row, ...]}.
    """
    tracks, active = [], []           # active: indices into tracks
    for fi, frame in enumerate(frames):
        entry = data[frame]
        boxes = [np.asarray(b, dtype=np.float64) for b in entry.get("boxes", [])]
        names = entry.get("names", [])
        scores = entry.get("scores", [1.0] * len(boxes))

        pairs = []
        for bi, (box, name) in enumerate(zip(boxes, names)):
            for ti in active:
                t = tracks[ti]
                if t["name"] != name:
                    continue
                d = float(np.linalg.norm(box[POS] - t["box"][-1][POS]))
                if d <= max_dist:
                    pairs.append((d, bi, ti))
        pairs.sort(key=lambda p: p[0])

        used_b, used_t = set(), set()
        assigned = {}
        for d, bi, ti in pairs:
            if bi in used_b or ti in used_t:
                continue
            used_b.add(bi); used_t.add(ti); assigned[bi] = ti

        for bi, (box, name) in enumerate(zip(boxes, names)):
            score = scores[bi] if bi < len(scores) else 1.0
            if bi in assigned:
                t = tracks[assigned[bi]]
            else:
                t = {"name": name, "idx": [], "box": [], "score": []}
                tracks.append(t)
            t["idx"].append(fi); t["box"].append(box); t["score"].append(score)

        # a track stays matchable until it has been missing for max_gap frames
        active = [ti for ti, t in enumerate(tracks) if fi - t["idx"][-1] <= max_gap]
    return tracks


def resample(track, fill_gaps):
    """Track samples on a contiguous frame grid, linearly filling short gaps."""
    idx = np.asarray(track["idx"])
    rows = np.stack(track["box"])
    scores = np.asarray(track["score"], dtype=np.float64)
    if not fill_gaps or len(idx) < 2:
        return idx, rows, scores, np.ones(len(idx), dtype=bool)

    grid = np.arange(idx[0], idx[-1] + 1)
    out = np.empty((len(grid), rows.shape[1]), dtype=np.float64)
    for c in range(rows.shape[1]):
        if c == YAW:                       # interpolate the doubled angle
            z = np.interp(grid, idx, np.cos(2 * rows[:, c])) + \
                1j * np.interp(grid, idx, np.sin(2 * rows[:, c]))
            out[:, c] = np.angle(z) / 2.0
        else:
            out[:, c] = np.interp(grid, idx, rows[:, c])
    sc = np.interp(grid, idx, scores)
    observed = np.isin(grid, idx)
    return grid, out, sc, observed


def smooth_track(rows, kernel):
    smoothed = rows.copy()
    smoothed[:, POS] = smooth_1d(rows[:, POS], kernel)
    smoothed[:, DIM] = smooth_1d(rows[:, DIM], kernel)
    z = np.stack([np.cos(2 * rows[:, YAW]), np.sin(2 * rows[:, YAW])], axis=1)
    z = smooth_1d(z, kernel)
    smoothed[:, YAW] = np.arctan2(z[:, 1], z[:, 0]) / 2.0
    return smoothed


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output_dir", type=str, required=True,
                    help="Run directory holding boxes_3d.json.")
    ap.add_argument("--out", type=str, default=None,
                    help="Where to write. Default: <output_dir>/boxes_3d_smoothed.json. "
                         "Pass <run>/boxes_3d.json to render it with raster_frames.py.")
    ap.add_argument("--sigma", type=float, default=2.0,
                    help="Gaussian width in frames. 0 disables smoothing.")
    ap.add_argument("--max_dist", type=float, default=3.0,
                    help="Association gate: max centre movement between frames, metres.")
    ap.add_argument("--max_gap", type=int, default=2,
                    help="Frames a track may go undetected and still continue.")
    ap.add_argument("--min_len", type=int, default=2,
                    help="Drop tracks seen in fewer than this many frames.")
    ap.add_argument("--no_fill_gaps", action="store_true",
                    help="Keep detection dropouts instead of interpolating across them.")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    src = output_dir / "boxes_3d.json"
    dst = Path(args.out) if args.out else output_dir / "boxes_3d_smoothed.json"
    data = json.loads(src.read_text())
    frames = sorted(data)

    tracks = associate(frames, data, args.max_dist, args.max_gap)
    kept = [t for t in tracks if len(t["idx"]) >= args.min_len]

    kernel = gaussian_kernel(args.sigma) if args.sigma > 0 else None
    per_frame = {fi: {"boxes": [], "names": [], "scores": []} for fi in range(len(frames))}
    filled = 0
    for t in kept:
        grid, rows, scores, observed = resample(t, not args.no_fill_gaps)
        rows = smooth_track(rows, kernel) if kernel is not None else rows
        filled += int((~observed).sum())
        for fi, row, sc in zip(grid, rows, scores):
            per_frame[int(fi)]["boxes"].append([float(v) for v in row])
            per_frame[int(fi)]["names"].append(t["name"])
            per_frame[int(fi)]["scores"].append(float(sc))

    out = {}
    for fi, frame in enumerate(frames):
        entry = dict(data[frame])          # keeps camera, lanes, traffic_lights
        entry["boxes"] = per_frame[fi]["boxes"]
        entry["names"] = per_frame[fi]["names"]
        entry["scores"] = per_frame[fi]["scores"]
        out[frame] = entry
    dst.write_text(json.dumps(out))

    before = sum(len(data[f].get("boxes", [])) for f in frames)
    after = sum(len(out[f]["boxes"]) for f in frames)
    print(f"frames {len(frames)}  tracks {len(tracks)} -> kept {len(kept)} "
          f"(dropped {len(tracks) - len(kept)} shorter than {args.min_len})")
    print(f"boxes {before} -> {after}  (+{filled} interpolated across dropouts)")
    print(f"sigma={args.sigma} frames, gate={args.max_dist} m, max_gap={args.max_gap}")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
