#!/usr/bin/env python3
"""Temporally smooths lift_frames_to_3d.py's boxes_3d.json.

Every frame is fit independently, so a parked car's box wanders by ~0.5 m and
breathes by ~10% in length from one frame to the next, and the rasterizer's
per-face palette makes that read as colour flicker: as the box tilts, the top
face (purple) grows or vanishes and the depth attenuation shifts.

Boxes carry no track ids, so this associates them across frames first (greedy
nearest-centroid within a class), then runs a Gaussian filter along time over
each track's centre, extent and heading.

Association also decides which boxes are objects at all, in both directions: a
track seen in one or two frames of a clip is a detector flicker, not a vehicle,
and --min_track_len deletes it everywhere it appeared; a track that goes missing
for a frame or three in the middle is the same detector losing an object it is
otherwise sure of, and --max_fill interpolates the hole shut. Either way a box
stops blinking, which is what the eye picks up in a video long before it
notices where the box actually is.

Heading is smoothed on the doubled angle. `_fit_box` reads it off the longer
minAreaRect edge, which is only defined up to +-pi, so exp(2i*yaw) is the
quantity that is actually continuous; averaging raw yaw would drag a box
through a spurious half-turn whenever the representative flips.
"""
import argparse
import json
from pathlib import Path

import numpy as np

# The size priors lift_frames_to_3d.py built each box from, needed to undo a
# per-frame class label and re-impose the track's settled one.
from lift_frames_to_3d import CLASS_LENGTH_PRIOR, CLASS_SIZE_PRIOR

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


def centre_depths(entry):
    """Camera-frame depth of each box centre, in metres."""
    transform = np.asarray(entry["camera"]["ego_to_camera"], dtype=np.float64)
    return [float((transform[:3, :3] @ np.asarray(b[:3], dtype=np.float64)
                   + transform[:3, 3])[2]) for b in entry.get("boxes", [])]


def projected_centres(entry):
    """Each box's centre projected to pixels, or None if it is behind the camera."""
    transform = np.asarray(entry["camera"]["ego_to_camera"], dtype=np.float64)
    intrinsics = np.asarray(entry["camera"]["intrinsics"], dtype=np.float64)
    out = []
    for box in entry.get("boxes", []):
        camera = transform[:3, :3] @ np.asarray(box[:3], dtype=np.float64) + transform[:3, 3]
        out.append(None if camera[2] <= 1e-3 else (intrinsics @ camera)[:2] / camera[2])
    return out


def associate(frames, data, max_dist, max_gap, cross_class=False, max_px=None):
    """Greedy nearest-centroid association, in pixels if `max_px` else in metres."""
    """Returns tracks: list of dicts {idx: [frame_index, ...], box: [row, ...]}.

    `cross_class` matters because the detector relabels an object mid-track on
    about 5% of tracks (car <-> truck). Gating association on the class splits
    such an object into two short tracks exactly where its box changes shape the
    most, so no temporal filter can see across the flip -- which is the one place
    it is needed. Matching across classes keeps the track whole and lets
    majority_name() settle the label afterwards.

    `max_px` gates on the projected centre instead of the 3D one. Boxes are
    anchored to their masks, so where they sit in the image is a measurement,
    while their depth is a monocular guess that can jump several metres between
    consecutive frames -- enough to blow a metric gate and split a track that
    never moved on screen. Observed: a car ahead went 12 m -> 16 m in one frame
    while its mask barely shifted.
    """
    tracks, active = [], []           # active: indices into tracks
    for fi, frame in enumerate(frames):
        entry = data[frame]
        boxes = [np.asarray(b, dtype=np.float64) for b in entry.get("boxes", [])]
        names = entry.get("names", [])
        scores = entry.get("scores", [1.0] * len(boxes))
        pixels = projected_centres(entry) if max_px else [None] * len(boxes)
        depths = centre_depths(entry)

        pairs = []
        for bi, (box, name) in enumerate(zip(boxes, names)):
            for ti in active:
                t = tracks[ti]
                if not cross_class and t["name"] != name:
                    continue
                if max_px and pixels[bi] is not None and t["pixel"] is not None:
                    d = float(np.linalg.norm(pixels[bi] - t["pixel"]))
                    gate = max_px
                else:
                    d = float(np.linalg.norm(box[POS] - t["box"][-1][POS]))
                    gate = max_dist
                if d <= gate:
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
                t = {"name": name, "idx": [], "box": [], "score": [], "slot": [],
                     "names": [], "pixel": None, "depth": []}
                tracks.append(t)
            t["idx"].append(fi); t["box"].append(box); t["score"].append(score)
            t["names"].append(name)
            t["pixel"] = pixels[bi]
            t["depth"].append(depths[bi])
            # Position within the frame's box list, so a filter that rewrites one
            # field can put it back without rebuilding the entry.
            t["slot"].append(bi)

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


def circular_median(angles: np.ndarray) -> float:
    """The angle minimising total absolute circular distance to `angles`.

    Restricted to the samples themselves, which is what makes it a median rather
    than a mean: on a circle there is no ordering to take a midpoint of, but the
    minimiser of summed absolute deviation is always attained at a sample.
    """
    difference = np.abs(np.angle(np.exp(1j * (angles[:, None] - angles[None, :]))))
    return float(angles[np.argmin(difference.sum(axis=1))])


def robust_angle_filter(yaws, window: int, inlier_rad: float) -> np.ndarray:
    """Median-then-trimmed-mean filter along a track's yaw, on the doubled angle.

    Median, not Gaussian: the artefact here is an isolated frame whose heading
    jumps tens of degrees and comes straight back (15% of frames move >10 deg and
    2% move >30 deg, in tracks that are otherwise steady). A Gaussian smears such
    a spike across its neighbours instead of removing it, and rounds off genuine
    steps as well. A median deletes the spike outright and still follows a real
    step as soon as it owns half the window -- 3 frames at window 5, ~0.1 s at
    30 fps -- so a crash still reads as a crash.

    The trimmed mean afterwards averages only the samples within `inlier_rad` of
    that median. It removes the staircase left by the heading search's discrete
    yaw grid without letting an outlier back in, and at a genuine step it averages
    over one side of the step only.

    Doubled angle throughout: yaw is defined up to +-pi, so exp(2i*yaw) is the
    quantity that is actually continuous across a flip of the representative.
    """
    doubled = 2.0 * np.asarray(yaws, dtype=np.float64)
    out = np.empty_like(doubled)
    half = max(window // 2, 0)
    for i in range(len(doubled)):
        neighbourhood = doubled[max(0, i - half):i + half + 1]
        median = circular_median(neighbourhood)
        offset = np.angle(np.exp(1j * (neighbourhood - median)))
        inliers = neighbourhood[np.abs(offset) <= inlier_rad]
        if len(inliers) == 0:
            out[i] = median
        else:
            out[i] = np.angle(np.mean(np.exp(1j * inliers)))
    return out / 2.0


def majority_name(track) -> str:
    """The track's label, as a detection-score-weighted vote over its samples.

    A single frame's relabelling should not redefine an object that forty other
    frames agree about, and the class decides which size prior the box was built
    from -- so a stray one changes its proportions, not just its caption.
    """
    weights = {}
    for name, score in zip(track["names"], track["score"]):
        weights[name] = weights.get(name, 0.0) + float(score)
    return max(weights.items(), key=lambda kv: kv[1])[0]


def class_proportions(name):
    """(length, width, height) the lifter would have given `name`, or None."""
    length = CLASS_LENGTH_PRIOR.get(name)
    cross = CLASS_SIZE_PRIOR.get(name)
    return None if length is None or cross is None else np.array([length, *cross], float)


def normalise_proportions(dims, names, label):
    """Re-shapes every box in a track to the proportions of its settled class.

    _anchor_box_to_mask sizes a box by scaling its class prior's proportions onto
    the mask, so a single frame relabelled car -> truck changes the box's shape,
    not just its caption: height went from a third of length to nearly half, which
    is the box visibly flipping from lying down to standing up. Majority voting
    fixes the label but not the geometry already baked in from the wrong prior,
    and the extent median cannot help either -- a class flip is a step, and the
    median preserves steps on purpose so that collisions survive it.

    Overall size is held fixed (the geometric mean of the three extents is
    preserved) so only the shape changes; the absolute scale stays whatever the
    mask fit made it, and is left to the extent filter.
    """
    target = class_proportions(label)
    if target is None:
        return dims
    out = dims.copy()
    for i, name in enumerate(names):
        source = class_proportions(name)
        if source is None or name == label:
            continue
        reshaped = dims[i] * (target / source)
        scale = np.exp(np.mean(np.log(np.maximum(dims[i], 1e-6)))) / \
            np.exp(np.mean(np.log(np.maximum(reshaped, 1e-6))))
        out[i] = reshaped * scale
    return out


def robust_scale_filter(values, window: int, inlier_frac: float) -> np.ndarray:
    """Median-then-trimmed-mean filter along a track's extent.

    Same shape of filter as robust_angle_filter and for the same reason: extent
    errors are isolated blow-ups, not gentle wander (12% of frames change an
    extent by more than a quarter, and the 99th percentile is a doubling). A
    median removes those while still tracking the genuine, steady growth of an
    object being approached, and follows a real step -- a class settling, a
    collision -- within half a window.

    The inlier band is relative because extent scales with range: a fixed metric
    threshold would either clip an approaching object's real growth or wave
    through an outlier on a distant one.
    """
    values = np.asarray(values, dtype=np.float64)
    out = np.empty_like(values)
    half = max(window // 2, 0)
    for i in range(len(values)):
        neighbourhood = values[max(0, i - half):i + half + 1]
        median = float(np.median(neighbourhood))
        inliers = neighbourhood[np.abs(neighbourhood - median) <= inlier_frac * abs(median)]
        out[i] = float(inliers.mean()) if len(inliers) else median
    return out


def smooth_track(rows, kernel, window: int, inlier_rad: float):
    smoothed = rows.copy()
    smoothed[:, POS] = smooth_1d(rows[:, POS], kernel)
    smoothed[:, DIM] = smooth_1d(rows[:, DIM], kernel)
    # Heading gets the robust filter rather than the Gaussian: its errors are
    # isolated outliers, not the low-amplitude wander that centre and extent show.
    smoothed[:, YAW] = robust_angle_filter(rows[:, YAW], window, inlier_rad)
    return smoothed


def _gap_fills(samples, name, max_fill):
    """Interpolated boxes for the frames in the middle of a track that carry none.

    The mirror of --min_track_len. A detector that fires once on nothing leaves a
    box that pops into existence; one that misses an object it has been tracking
    for a second leaves a hole, and a box vanishing for two frames and coming
    back reads exactly as badly. Both are the detector being unreliable over a
    handful of frames, and both are answered from the same fact -- how long the
    track around them is.

    This is the one place the in-place path moves a centre, and it has to: there
    is no mask in a frame with no detection, so nothing to anchor to. Every
    filled frame is bracketed by two real observations at most --max_fill apart,
    which at 20 fps is 0.15 s, so a linear interpolation between them is well
    inside the error of the boxes it is bridging.

    :param samples: (frame index, box row, score) per observed frame, in order
    :returns: (frame index, box row, name, score) per filled frame
    """
    if max_fill <= 0:
        return []
    fills = []
    for (frame_a, row_a, score_a), (frame_b, row_b, score_b) in zip(samples, samples[1:]):
        missing = frame_b - frame_a - 1
        if not 1 <= missing <= max_fill:
            continue
        start, end = np.asarray(row_a, float), np.asarray(row_b, float)
        for step in range(1, missing + 1):
            weight = step / (missing + 1.0)
            row = (1.0 - weight) * start + weight * end
            # Heading on the doubled angle, as everywhere else here: yaw is only
            # defined up to +-pi, so lerping it raw would swing a box through a
            # half-turn whenever the two ends picked different representatives.
            row[YAW] = np.angle((1.0 - weight) * np.exp(2j * start[YAW])
                                + weight * np.exp(2j * end[YAW])) / 2.0
            fills.append((frame_a + step, [float(v) for v in row], name,
                          float((1.0 - weight) * score_a + weight * score_b)))
    return fills


def _insert_fills(out, frames, fills) -> int:
    """Appends the interpolated boxes to their frames' parallel lists.

    Appended rather than inserted in track order: nothing downstream reads any
    meaning into a box's position within a frame, and appending leaves every
    slot index the filtering pass used still valid.
    """
    for fi, row, name, score in fills:
        entry = out[frames[fi]]
        entry.setdefault("boxes", []).append(row)
        entry.setdefault("names", []).append(name)
        if "scores" in entry:
            entry["scores"].append(score)
    return len(fills)


def _drop_slots(out, frames, dropped) -> int:
    """Removes the listed box positions from each frame's parallel lists.

    A box detected in one or two frames of a clip is a flicker, not an object:
    the detector fires once on an oncoming vehicle across the divider, or on a
    reflection, and the box pops into existence for a frame and is gone -- which
    reads far worse in a video than the missing detection would. Association
    already knows how long each object was actually seen, so this is the natural
    place to act on it: a track that never lasted is removed everywhere it
    appeared, rather than faded or interpolated into something it never was.

    Not folded into the loop above: `boxes`, `names` and `scores` are addressed
    by index throughout that pass, so deletions have to wait until the last
    write is done. Descending order for the same reason -- popping slot 3 before
    slot 5 would move slot 5.
    """
    removed = 0
    for fi, slots in dropped.items():
        entry = out[frames[fi]]
        for slot in sorted(slots, reverse=True):
            for field in ("boxes", "names", "scores"):
                if field in entry and slot < len(entry[field]):
                    entry[field].pop(slot)
            removed += 1
    return removed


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
    ap.add_argument("--max_px", type=float, default=120.0,
                    help="Association gate in pixels on the projected box centre, used by "
                         "--in_place instead of --max_dist. 0 falls back to metres.")
    ap.add_argument("--max_gap", type=int, default=2,
                    help="Frames a track may go undetected and still continue.")
    ap.add_argument("--min_len", type=int, default=2,
                    help="Drop tracks seen in fewer than this many frames.")
    ap.add_argument("--min_track_len", type=int, default=3,
                    help="--in_place only: drop every box of a track detected in fewer than "
                         "this many frames. 0 keeps them all.")
    ap.add_argument("--max_fill", type=int, default=3,
                    help="--in_place only: interpolate a track's box across dropouts of up "
                         "to this many consecutive frames, so an object the detector loses "
                         "for a moment does not blink out. 0 leaves the holes.")
    ap.add_argument("--no_fill_gaps", action="store_true",
                    help="Keep detection dropouts instead of interpolating across them.")
    ap.add_argument("--in_place", "--yaw_only", dest="in_place", action="store_true",
                    help="Filter heading and extent, writing every input box back with its "
                         "centre untouched. Use this downstream of lift_frames_to_3d.py's "
                         "mask anchoring: moving a box's centre would slide it off the "
                         "detection it was anchored to, while heading and extent are the "
                         "fields the anchoring leaves free to jitter.")
    ap.add_argument("--no_size", action="store_true",
                    help="Filter heading only, leaving extent exactly as lifted.")
    ap.add_argument("--size_window", type=int, default=5,
                    help="Frames in the extent median window (odd).")
    ap.add_argument("--size_inlier_frac", type=float, default=0.25,
                    help="Extents within this fraction of the window median are averaged; "
                         "the rest are discarded as outliers.")
    ap.add_argument("--max_shrink", type=float, default=0.90,
                    help="Floor on how far the extent filter may shrink a box, as a "
                         "fraction of its lifted size. Asymmetric on purpose: "
                         "lift_frames_to_3d.py already shrank each box to the edge of its "
                         "mask-coverage floor, so shrinking further is the only direction "
                         "that breaks coverage, while growing never does. Set to 0 to let "
                         "the filter shrink freely.")
    ap.add_argument("--yaw_window", type=int, default=5,
                    help="Frames in the heading median window (odd). Larger rejects longer "
                         "bursts of flicker but delays a genuine turn by half the window.")
    ap.add_argument("--yaw_inlier_deg", type=float, default=15.0,
                    help="Headings within this of the window median are averaged; the rest "
                         "are discarded as outliers.")
    args = ap.parse_args()
    inlier_rad = np.radians(args.yaw_inlier_deg) * 2.0   # doubled-angle domain

    output_dir = Path(args.output_dir)
    src = output_dir / "boxes_3d.json"
    dst = Path(args.out) if args.out else output_dir / "boxes_3d_smoothed.json"
    data = json.loads(src.read_text())
    frames = sorted(data)

    # A dropout can only be filled if the track survived it in the first place,
    # so association has to look at least as far across a gap as --max_fill does.
    max_gap = max(args.max_gap, args.max_fill) if args.in_place else args.max_gap
    tracks = associate(frames, data, args.max_dist, max_gap,
                       cross_class=args.in_place,
                       max_px=args.max_px if args.in_place else None)

    if args.in_place:
        out = {frame: dict(data[frame]) for frame in frames}
        for frame in frames:
            out[frame]["boxes"] = [list(b) for b in data[frame].get("boxes", [])]
            out[frame]["names"] = list(data[frame].get("names", []))
            # Copied like the other two: dict() above is shallow, and _drop_slots
            # pops from these lists.
            if "scores" in out[frame]:
                out[frame]["scores"] = list(data[frame]["scores"])
        moved, resized, relabelled = [], [], 0
        # Slots to delete, per frame index. Collected while filtering and applied
        # afterwards, because every other write here addresses a box by its
        # position in the frame's list -- removing one mid-pass would renumber
        # the ones behind it.
        dropped = {}
        fills = []
        for t in tracks:
            if args.min_track_len and len(t["idx"]) < args.min_track_len:
                for fi, slot in zip(t["idx"], t["slot"]):
                    dropped.setdefault(fi, set()).add(slot)
                continue
            if len(t["idx"]) < 2:
                continue
            yaws = np.array([b[YAW] for b in t["box"]])
            filtered = robust_angle_filter(yaws, args.yaw_window, inlier_rad)
            label = majority_name(t)
            dims = np.stack([b[DIM] for b in t["box"]])
            if not args.no_size:
                dims = normalise_proportions(dims, t["names"], label)
                lifted = dims
                # Filter the *angular* size, not the metric one. What pulses on
                # screen is dims/depth; a box's metric extent is that times a
                # monocular depth that jumps several metres between frames, and
                # the lifter scales the two together so the projection stays put.
                # Smoothing metric extent alone therefore breaks that pairing and
                # leaves the visible size just as jumpy (measured: projected-area
                # change per frame went 9% -> 8%, i.e. nothing).
                depth = np.maximum(np.asarray(t["depth"], dtype=np.float64), 1e-3)[:, None]
                angular = np.stack([robust_scale_filter(v, args.size_window,
                                                        args.size_inlier_frac)
                                    for v in (dims / depth).T], axis=1)
                dims = angular * depth
                dims = np.maximum(dims, lifted * args.max_shrink)
            samples = []
            for k, (fi, slot) in enumerate(zip(t["idx"], t["slot"])):
                row = out[frames[fi]]["boxes"][slot]
                moved.append(abs(np.angle(np.exp(1j * 2 * (filtered[k] - row[YAW]))) / 2))
                resized.append(np.max(np.abs(dims[k] - row[DIM]) / np.maximum(row[DIM], 1e-6)))
                row[YAW] = float(filtered[k])
                row[DIM] = [float(v) for v in dims[k]]
                if slot < len(out[frames[fi]]["names"]):
                    relabelled += out[frames[fi]]["names"][slot] != label
                    out[frames[fi]]["names"][slot] = label
                scores = out[frames[fi]].get("scores", [])
                samples.append((fi, list(row),
                                float(scores[slot]) if slot < len(scores) else 1.0))
            # Built from the rows as just written, so an interpolated box lands
            # between its neighbours' filtered heading and extent, not between
            # the raw fits they replaced.
            fills.extend(_gap_fills(samples, label, args.max_fill))

        removed = _drop_slots(out, frames, dropped)
        inserted = _insert_fills(out, frames, fills)
        dst.write_text(json.dumps(out))
        moved = np.degrees(moved) if moved else np.zeros(1)
        resized = np.array(resized) if len(resized) else np.zeros(1)
        print(f"frames {len(frames)}  tracks {len(tracks)}  in-place filter "
              f"(yaw window={args.yaw_window}/{args.yaw_inlier_deg} deg, "
              f"size window={args.size_window}/{args.size_inlier_frac:.0%})")
        print(f"headings changed: median {np.median(moved):.1f} deg, "
              f"p90 {np.percentile(moved, 90):.1f} deg, max {moved.max():.1f} deg")
        print(f"extents changed:  median {np.median(resized):.0%}, "
              f"p90 {np.percentile(resized, 90):.0%}, max {resized.max():.0%}")
        print(f"boxes relabelled to their track's majority class: {relabelled}")
        print(f"boxes dropped with tracks shorter than {args.min_track_len} frames: "
              f"{removed} (in {len(dropped)} frames)")
        print(f"boxes interpolated across dropouts of up to {args.max_fill} frames: "
              f"{inserted}")
        print(f"wrote {dst}")
        return

    kept = [t for t in tracks if len(t["idx"]) >= args.min_len]

    kernel = gaussian_kernel(args.sigma) if args.sigma > 0 else None
    per_frame = {fi: {"boxes": [], "names": [], "scores": []} for fi in range(len(frames))}
    filled = 0
    for t in kept:
        grid, rows, scores, observed = resample(t, not args.no_fill_gaps)
        rows = (smooth_track(rows, kernel, args.yaw_window, inlier_rad)
                if kernel is not None else rows)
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
