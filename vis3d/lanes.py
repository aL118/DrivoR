"""
Turns detect_lanes.py's per-frame lane masks into 3D polylines for the
rasterized view.

The lifting deliberately does not use the per-pixel depth of the lane markings
themselves, the way lift_frames_to_3d.py lifts object masks. Measured on this
footage, UniDepth's road surface is not planar: lane pixels come back at
z = +0.47 m on average within 10 m of the camera and z = -0.3 m or so beyond
it, so a per-pixel lift produces lines that float off the road near the camera
and sink through it further out -- an obvious artefact in a 3D view, and a
wrong one in the exported geometry. Lane markings are painted *on* the road,
so the road surface is the right constraint: this fits one ground plane to the
lane points and intersects each polyline vertex's viewing ray with it.

Note the overlay is exact regardless of which plane is fitted: every point on
a viewing ray projects back to the pixel the ray came from, so the drawn line
always lands on the painted marking. The plane only decides where along the
ray the point sits, which affects the exported 3D coordinates and the
renderer's depth shading -- not the alignment.

That invariance is also why a bad plane is easy to miss, and why the guards
here act on the extension rather than on the drawn overlay. A plane is only
used if it actually explains the lane points (MIN_PLANE_INLIER_FRACTION),
falling back to flat ground when the frame's depth is too degenerate to define
a surface; each extended stretch stops where it stops receding to the horizon
(_keep_receding), and again where it leaves the frame (EXTEND_FRAME_MARGIN).
Without them, a frame whose depth had collapsed fitted planes tilted up to 41
degrees and offset by 26 m, and the extension followed one 6 m under the road
and 15000 px off the side of the image, or up over the horizon and out of the
top of the frame as a line ruled across the sky.

Expect the fitted plane to be noticeably tilted rather than z = 0. The ego
frame here (lift_frames_to_3d._camera_to_ego) is a pure axis remap of the
camera frame, so it inherits the camera's mounting pitch: a dashcam angled
down puts the road plane at a tilt in these coordinates, on top of any real
road slope. That is the same frame the boxes are lifted into, which is what
matters -- lanes and boxes stay mutually consistent -- but it does mean the
exported lane z is not a height above the road.
"""
import cv2
import numpy as np

# Dashed markings arrive as a string of separate blobs. Closing with a tall,
# narrow kernel bridges the gaps along the direction a lane runs in the image
# (roughly vertical for a forward-facing camera) without merging neighbouring
# lanes, which are separated horizontally.
DASH_BRIDGE_KERNEL = (5, 41)  # (width, height) in pixels at 1080p

# Components smaller than this are noise -- kerb glare, wet patches, the odd
# stripe of a crosswalk clipped by the mask.
MIN_COMPONENT_PIXELS = 200
# ... and a component must span at least this many image rows to be a lane
# rather than a horizontal marking (stop bar, crosswalk stripe).
MIN_COMPONENT_ROWS = 40

# A lane divider runs *along* the road; a stop bar, a crosswalk stripe or the
# kerb of a side road runs across it. Tested on the lifted polyline rather than
# on the mask, because the image tells you nothing here: a nearby edge line is
# almost horizontal in the image purely because it is close, and rejecting on
# image aspect throws it away along with the stop bars.
MIN_ALONG_ROAD_RATIO = 0.7

# Half-width of the moving average applied to the centreline's column values.
# The mask edge is ragged at the pixel level and a marking's own width varies
# (dash ends, glare), which shows up as visible kinks once the polyline is
# drawn; lanes are smooth over any real curvature at this sampling rate.
SMOOTHING_HALF_WIDTH = 2

# The polyline takes one vertex per this many image rows. Lanes are smooth, so
# this is about keeping the exported geometry small rather than about fidelity.
ROW_STEP = 8

# Plane fit. Inlier band is generous because it only has to separate the road
# surface from gross outliers (a lane pixel that landed on a car bumper).
RANSAC_ITERATIONS = 200
RANSAC_INLIER_BAND = 0.15  # metres
MIN_PLANE_POINTS = 50

# Fraction of the lane points the fitted plane must actually explain before it
# is trusted. Lane markings are painted on one surface, so when the depth
# behind them is sound a single plane accounts for essentially all of them:
# measured 1.00 on beepbeep, with a median residual of 2-19 mm. A frame whose
# depth has collapsed has no surface to find, and the fit degenerates without
# failing -- on changelane it returned planes tilted up to 41 degrees, offset
# by as much as 26 m, explaining only 24-56% of the points.
#
# Those planes are invisible in the overlay (a ray-plane intersection
# reprojects to its own pixel whatever the plane is, see the module docstring)
# but they are what _extend follows, and following one put the near end of a
# lane 6 m under the road, drawn diving through the ego's own bonnet. Falling
# back to nominal flat ground is both safer and honest: it says the frame gave
# no usable surface rather than inventing a steeply banked one.
MIN_PLANE_INLIER_FRACTION = 0.8

# Beyond this the ray is so close to parallel with the road that a metre of
# plane error becomes tens of metres of range error, and the marking is a
# couple of pixels wide anyway.
MAX_RANGE = 60.0

# --- Extrapolation ---------------------------------------------------------
# A camera only sees paint where nothing is parked on top of it, so a detected
# marking stops at the first vehicle ahead. The road does not, and neither does
# the map-derived raster this is meant to match, so each lane is continued as a
# straight line to NEAR_RANGE..EXTEND_RANGE. Only the direction is extrapolated;
# the observed vertices are kept as measured.
EXTEND_RANGE = 60.0            # forward distance to continue lanes out to
NEAR_RANGE = 2.0               # ... and back towards the ego to
RESAMPLE_STEP = 1.0            # spacing of the extrapolated vertices, metres

# Fragments of one lane, split by whatever occluded it, are rejoined when their
# lateral offsets agree to within this. Too loose and neighbouring lanes merge
# into one; a lane is ~3.5 m from its neighbour, so this has plenty of margin.
MERGE_LATERAL_TOLERANCE = 0.7

# ... but lateral agreement alone does not say two fragments are one marking,
# because the markings that are close enough to agree are exactly the ones that
# run side by side: a double centre line, a lane line beside the shoulder edge,
# the two rails of a wide marking split down the middle by the mask. What
# separates those from a genuine occlusion is where they sit *along* the road.
# An occluder hides a stretch of paint, so the fragments it leaves lie end to
# end and hardly overlap in forward distance; two parallel markings overlap
# over the whole of the shorter one. So a merge is allowed only when the
# fragments share no more than this fraction of the shorter one's span.
#
# Merging a parallel pair does not merely place the line badly -- the merged
# fragments are sorted by forward distance, which interleaves the two rows of
# vertices, so the polyline zigzags from one marking to the other and back at
# every step. buick_nearmiss frame 31 joined two markings 0.5 m apart that
# overlapped over all 12 m of the shorter, and drew the pair as a 40-rung
# ladder across the road.
MAX_MERGE_OVERLAP_FRACTION = 0.25

# Direction is fitted to the whole fragment, except for fragments long enough
# that their far end is a better guide than a chord across the whole arc. Half
# of a short fragment is mostly noise: measured on this footage, fitting the
# far half of a ~10 m fragment steepened the extrapolated slope by 50% (-0.13
# to -0.20), moving the line 3 m sideways at 60 m for no gain in fidelity.
LONG_FRAGMENT_SPAN = 20.0
DIRECTION_FIT_FRACTION = 0.5
MIN_DIRECTION_POINTS = 3

# A fragment shorter than this says almost nothing about direction -- extending
# it to 60 m would be inventing geometry, so it is left as measured. The edge
# line in the bottom corner of a frame is the usual case: seen almost side-on
# over 2 m, it fits slopes around 0.7, which would fling the extension 40 m
# sideways.
MIN_SPAN_TO_EXTEND = 3.0

# ... and even a long fragment is not extended along an implausible heading;
# 0.35 is a ~19 degree divergence from the ego's own direction, well beyond
# any lane the ego is driving along and into "this fit is wrong" territory.
MAX_EXTEND_SLOPE = 0.35

# How far outside the frame an extended vertex may still be trusted, as a
# multiple of the image size.
#
# The extension is the only geometry here with no ray behind it. A measured
# vertex is a ray-plane intersection, so it reprojects onto the pixel it came
# from whatever the plane is (see the module docstring) -- which means a badly
# fitted plane is invisible until _extend follows it somewhere the camera never
# looked. Measured on this footage: a frame whose plane came back as
# z = 0.170x - 6.485 (the road 6.5 m below the camera at the ego origin, tilted
# up 9.7 degrees) put the near end of a lane 7.6 m below a camera 2 m away, and
# the vertex landed 15709 px off the left edge -- drawn as a streak from there
# to the on-screen measured end.
#
# The bound has to be looser than the frame itself, because a lane really does
# leave it at close range: the ego's own markings pass out of the bottom edge.
# One full frame of overshoot separates the two cases cleanly -- clips whose
# depth supports a sane plane (beepbeep, redlight) produce no extended vertex
# beyond it at all, while the degenerate frames overshoot it by ten times.
EXTEND_FRAME_MARGIN = 1.0

# Slack, in pixels, on the "an extension must recede" test below. The vertices
# are samples of a straight line on a plane, so their image rows are exactly
# monotonic when the plane is sane; this only absorbs a vertex that barely
# moves at all.
EXTEND_ROW_TOLERANCE = 0.5


def _fit_ground_plane(points_ego: np.ndarray):
    """Fits z = a*x + b*y + c to (3, N) ego points by RANSAC, refined by least
    squares on the inliers. Returns (a, b, c), or None if there is not enough
    to fit -- the caller then falls back to the nominal z = 0 ground."""
    if points_ego.shape[1] < MIN_PLANE_POINTS:
        return None

    design = np.stack([points_ego[0], points_ego[1], np.ones(points_ego.shape[1])], axis=1)
    heights = points_ego[2]

    rng = np.random.default_rng(0)  # fixed seed: same frames must lift identically
    best_inliers = None
    for _ in range(RANSAC_ITERATIONS):
        sample = rng.choice(design.shape[0], size=3, replace=False)
        try:
            model = np.linalg.solve(design[sample], heights[sample])
        except np.linalg.LinAlgError:
            continue  # the three points were collinear in the ground plane
        inliers = np.abs(design @ model - heights) <= RANSAC_INLIER_BAND
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    if best_inliers is None or best_inliers.sum() < MIN_PLANE_POINTS:
        return None
    model = np.linalg.lstsq(design[best_inliers], heights[best_inliers], rcond=None)[0]

    # Scored on every point rather than on RANSAC's own inliers, which would
    # just restate the sample the model was chosen from. A plane that leaves
    # most of the road unexplained is not a road (MIN_PLANE_INLIER_FRACTION).
    explained = np.abs(design @ model - heights) <= RANSAC_INLIER_BAND
    if explained.mean() < MIN_PLANE_INLIER_FRACTION:
        return None
    return model


def _component_polyline(component: np.ndarray) -> np.ndarray:
    """Centreline of one connected component, as (N, 2) pixel coordinates
    ordered far-to-near (top of the image down).

    Taken as the mean column per row: a lane marking is much taller than it is
    wide in the image, so its per-row mean is its centreline. Skeletonisation
    would be the general answer but needs ximgproc, and buys nothing for a
    shape this simple.
    """
    rows = np.nonzero(component.any(axis=1))[0]
    rows = rows[::ROW_STEP]
    if len(rows) < 2:
        return np.empty((0, 2))
    columns = np.array([component[row].nonzero()[0].mean() for row in rows])

    window = 2 * SMOOTHING_HALF_WIDTH + 1
    if len(columns) >= window:
        # 'edge' padding rather than zero padding, so the ends of the line stay
        # where they are instead of being pulled towards the image border.
        padded = np.pad(columns, SMOOTHING_HALF_WIDTH, mode="edge")
        columns = np.convolve(padded, np.ones(window) / window, mode="valid")
    return np.stack([columns, rows.astype(np.float64)], axis=1)


def _rays_to_ego(pixels: np.ndarray, intrinsics: np.ndarray, camera_height: float):
    """Viewing rays through `pixels` ((N, 2) as x, y), as (origin, directions)
    in ego coordinates: origin (3,), directions (N, 3).

    The rotation is the direction-only part of lift_frames_to_3d._camera_to_ego
    (camera x-right/y-down/z-forward -> ego x-forward/y-left/z-up); the camera
    height becomes the ray origin instead of a translation on every point.
    """
    homogeneous = np.concatenate([pixels, np.ones((len(pixels), 1))], axis=1)
    directions_cam = homogeneous @ np.linalg.inv(intrinsics).T
    directions_ego = np.stack([directions_cam[:, 2], -directions_cam[:, 0], -directions_cam[:, 1]], axis=1)
    return np.array([0.0, 0.0, camera_height]), directions_ego


def _intersect_ground(origin, directions, plane) -> np.ndarray:
    """Intersects each ray with z = a*x + b*y + c, returning (N, 3) ego points
    with the misses dropped: rays pointing at or above the horizon never meet
    the road, and those past MAX_RANGE are not worth keeping."""
    a, b, c = plane
    # Substituting origin + t*direction into z - (a*x + b*y + c) = 0.
    numerator = a * origin[0] + b * origin[1] + c - origin[2]
    denominator = directions[:, 2] - a * directions[:, 0] - b * directions[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = numerator / denominator
    points = origin + t[:, None] * directions
    valid = np.isfinite(t) & (t > 0) & (np.hypot(points[:, 0], points[:, 1]) <= MAX_RANGE)
    return points[valid]


def _project_ego(points: np.ndarray, intrinsics: np.ndarray, camera_height: float) -> np.ndarray:
    """(N, 2) pixel coordinates of ego-frame `points` ((N, 3)).

    The inverse of the mapping _rays_to_ego builds its rays with: ego
    (x-forward, y-left, z-up) with the camera at `camera_height` back to camera
    (x-right, y-down, z-forward).
    """
    camera = np.stack([-points[:, 1], camera_height - points[:, 2], points[:, 0]], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (camera @ intrinsics.T)[:, :2] / camera[:, 2:3]


def _keep_inside_frame(points: np.ndarray, intrinsics: np.ndarray, camera_height: float,
                       image_shape) -> np.ndarray:
    """Trims `points` -- ordered outward from the measured end -- at the first
    vertex that leaves the frame by more than EXTEND_FRAME_MARGIN.

    Truncated rather than filtered: the extension walks away from the measured
    data one step at a time, so once it has left the frame nothing further out
    is any more trustworthy, and keeping a later vertex that happens to land
    back inside would draw a segment across the whole image to reach it.
    """
    if len(points) == 0:
        return points
    height, width = image_shape
    pixels = _project_ego(points, intrinsics, camera_height)
    inside = (
        np.isfinite(pixels).all(axis=1)
        & (points[:, 0] > 0)  # behind the camera has no projection to bound
        & (pixels[:, 0] >= -EXTEND_FRAME_MARGIN * width)
        & (pixels[:, 0] <= (1.0 + EXTEND_FRAME_MARGIN) * width)
        & (pixels[:, 1] >= -EXTEND_FRAME_MARGIN * height)
        & (pixels[:, 1] <= (1.0 + EXTEND_FRAME_MARGIN) * height)
    )
    outside = np.nonzero(~inside)[0]
    return points if len(outside) == 0 else points[:outside[0]]


def _keep_receding(points: np.ndarray, anchor: np.ndarray, at_far_end: bool,
                   intrinsics: np.ndarray, camera_height: float) -> np.ndarray:
    """Trims `points` -- ordered outward from the measured end at `anchor` --
    at the first vertex that walks the wrong way up the image.

    Road surface recedes to a horizon: step away from the ego along a lane and
    each vertex projects higher in the frame (smaller row), step back towards
    the ego and each projects lower. That holds for any plane the camera is
    above and looking along, so an extension that breaks it is following a
    plane that is not a road.

    This is the one artefact EXTEND_FRAME_MARGIN cannot catch, because it stays
    comfortably inside the frame. Measured on changelane: a jam frame whose
    depth put the road at a 10 degree downward tilt sent the near extension of
    the ego's own lane *up* over the horizon -- 2 m in front of the car and
    drawn off the top edge, so the lane read as a line ruled across the sky --
    while the far extension of the same lane sank steadily below the measured
    end it grew out of. Both directions are wrong in the same way and both stop
    here, at the first vertex, leaving the measured part untouched.
    """
    if len(points) == 0:
        return points
    rows = _project_ego(np.concatenate([anchor[None], points]),
                        intrinsics, camera_height)[:, 1]
    # Rows must fall along a near extension and rise along a far one.
    steps = np.diff(rows) * (-1.0 if at_far_end else 1.0)
    bad = np.nonzero(~(np.isfinite(steps) & (steps >= -EXTEND_ROW_TOLERANCE)))[0]
    return points if len(bad) == 0 else points[:bad[0]]


def _lateral_fit(points: np.ndarray, at_far_end: bool):
    """Fits y = m*x + b to one end of a lane, returning (m, b).

    Only the end being extended is fitted, so a curving lane is continued
    along its local tangent rather than along the chord of its whole arc.
    """
    ordered = points[np.argsort(points[:, 0])]
    if np.ptp(ordered[:, 0]) >= LONG_FRAGMENT_SPAN:
        take = max(MIN_DIRECTION_POINTS, int(round(DIRECTION_FIT_FRACTION * len(ordered))))
        ordered = ordered[-take:] if at_far_end else ordered[:take]
    if len(ordered) < 2 or np.ptp(ordered[:, 0]) < 1e-6:
        return None
    return np.polyfit(ordered[:, 0], ordered[:, 1], 1)


def _overlap_fraction(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of the shorter fragment's forward span that both cover.

    0 for fragments lying end to end along the road -- the shape an occluded
    marking leaves -- and 1 for one running alongside the other.
    """
    low = max(a[:, 0].min(), b[:, 0].min())
    high = min(a[:, 0].max(), b[:, 0].max())
    if high < low:
        return 0.0
    shorter = min(np.ptp(a[:, 0]), np.ptp(b[:, 0]))
    # A fragment with no span at all is a point; it overlaps entirely or not,
    # and the comparison above has already settled which.
    return 1.0 if shorter < 1e-6 else min(1.0, (high - low) / shorter)


def _merge_fragments(polylines: list) -> list:
    """Joins polylines that are pieces of the same marking.

    Two fragments belong together when the far end of one, extended, passes
    through the other at the other's own forward distances *and* the two do not
    cover the same stretch of road (MAX_MERGE_OVERLAP_FRACTION) -- which is
    exactly the situation a vehicle parked over the paint creates, and is not
    the situation two markings running side by side create.
    """
    remaining = sorted(polylines, key=lambda p: -np.ptp(p[:, 0]))  # longest first: best direction
    merged = []
    while remaining:
        lane = remaining.pop(0)
        absorbed = True
        while absorbed:  # a fragment joined on may reach fragments the original could not
            absorbed = False
            fit = _lateral_fit(lane, at_far_end=True)
            if fit is None:
                break
            # Rebuilt rather than removed from: `remaining` holds arrays, and
            # list.remove would compare them elementwise.
            unmatched = []
            for candidate in remaining:
                predicted = np.polyval(fit, candidate[:, 0])
                if np.median(np.abs(predicted - candidate[:, 1])) <= MERGE_LATERAL_TOLERANCE \
                        and _overlap_fraction(lane, candidate) <= MAX_MERGE_OVERLAP_FRACTION:
                    lane = np.concatenate([lane, candidate])
                    absorbed = True
                else:
                    unmatched.append(candidate)
            remaining = unmatched
            if absorbed:
                lane = lane[np.argsort(lane[:, 0])]
        merged.append(lane)
    return merged


def _extend(points: np.ndarray, plane, intrinsics: np.ndarray, camera_height: float,
            image_shape) -> np.ndarray:
    """Continues a lane straight out to EXTEND_RANGE and back to NEAR_RANGE.

    The measured vertices are kept untouched in the middle; only the added
    stretches are model-generated. Heights come from the ground plane, so the
    extension stays on the same surface the lane was lifted onto -- and each
    stretch stops as soon as it stops behaving like a road, either by ceasing to
    recede towards the horizon (_keep_receding) or by leaving the frame
    (EXTEND_FRAME_MARGIN), so a badly fitted plane truncates the extension
    instead of flinging it across the image.
    """
    if np.ptp(points[:, 0]) < MIN_SPAN_TO_EXTEND:
        return points

    a, b, c = plane
    ordered = points[np.argsort(points[:, 0])]
    pieces = []
    for at_far_end in (False, True):
        fit = _lateral_fit(ordered, at_far_end)
        if fit is None or abs(fit[0]) > MAX_EXTEND_SLOPE:
            continue
        if at_far_end:
            start, stop = ordered[-1, 0] + RESAMPLE_STEP, EXTEND_RANGE
        else:
            start, stop = NEAR_RANGE, ordered[0, 0] - RESAMPLE_STEP
        if stop < start:
            continue
        x = np.arange(start, stop + RESAMPLE_STEP / 2, RESAMPLE_STEP)
        y = np.polyval(fit, x)
        piece = np.stack([x, y, a * x + b * y + c], axis=1)
        # Both stretches are built in increasing x, but the near one grows
        # *away* from the measured vertices as x decreases; reverse it so
        # truncation always keeps the end that adjoins them.
        if not at_far_end:
            piece = piece[::-1]
        piece = _keep_receding(piece, ordered[-1] if at_far_end else ordered[0],
                               at_far_end, intrinsics, camera_height)
        piece = _keep_inside_frame(piece, intrinsics, camera_height, image_shape)
        if not at_far_end:
            piece = piece[::-1]
        if len(piece) == 0:
            continue
        pieces.append((piece, at_far_end))

    near = [p for p, far in pieces if not far]
    far = [p for p, far in pieces if far]
    return np.concatenate(near + [ordered] + far)


def lane_polylines(mask: np.ndarray, points_cam: np.ndarray, intrinsics: np.ndarray,
                   camera_height: float) -> list:
    """Lifts one frame's lane mask into 3D polylines.

    :param mask: boolean lane mask, (H, W), at the point map's resolution
    :param points_cam: UniDepth point map, (3, H, W), camera frame
    :param intrinsics: 3x3 pinhole intrinsics the point map is expressed in
    :param camera_height: ego-frame height of the camera (lift_frames_to_3d.CAMERA_HEIGHT)
    :return: list of (N, 3) ego-frame polylines, ordered far-to-near
    """
    bridged = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, DASH_BRIDGE_KERNEL))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)

    # One plane for the whole frame, fitted to every lane pixel with a valid
    # depth -- far more points than any single marking has, and they all lie on
    # the same road surface.
    depth_valid = mask & (points_cam[2] > 1e-3)
    x_cam, y_cam, z_cam = points_cam[:, depth_valid]
    plane = _fit_ground_plane(np.stack([z_cam, -x_cam, camera_height - y_cam]))
    if plane is None:
        plane = (0.0, 0.0, 0.0)  # nominal flat ground at the camera's own height

    polylines = []
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < MIN_COMPONENT_PIXELS or \
                stats[label, cv2.CC_STAT_HEIGHT] < MIN_COMPONENT_ROWS:
            continue
        pixels = _component_polyline(labels == label)
        if len(pixels) < 2:
            continue
        origin, directions = _rays_to_ego(pixels, intrinsics, camera_height)
        points = _intersect_ground(origin, directions, plane)
        if len(points) < 2:
            continue
        along, across = np.ptp(points[:, 0]), np.ptp(points[:, 1])
        if along < MIN_ALONG_ROAD_RATIO * across:
            continue
        polylines.append(points)

    # Rejoin before extending: two fragments of one marking give a far better
    # direction together than either does alone.
    return [_extend(lane, plane, intrinsics, camera_height, mask.shape[:2])
            for lane in _merge_fragments(polylines)]
