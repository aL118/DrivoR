"""
Traffic-light helpers shared by the vis3d pipeline: recognising a
GroundingDINO detection as a traffic light, reading its lit state (red /
yellow / green) off the frame pixels, and the fixed cuboid dimensions the
renderer draws it with.

The state has to come from the image itself: unlike the navsim/nuPlan path
(navsim/visualization/raster.py), which reads a logged per-lane-connector
traffic-light status out of the map database, raw video frames carry no such
annotation -- the only evidence of the state is which lamp of the housing is
lit. So this classifies the housing's own pixels by hue, which is what a human
reads the light by too.

Dimensions are fixed rather than fitted (RAP models traffic lights as upright
cuboids with fixed dimensions, and the same constants live in
visualization/renderer.py's ScenarioRenderer for the navsim path): a traffic
light is a small, thin, self-similar object, so a mask-fitted box is dominated
by monocular-depth noise -- the mask is a few dozen pixels at 30-80 m, where
the depth band those pixels span is far wider than the housing itself.
"""
import cv2
import numpy as np

# (length, width, height) in metres, matching renderer.py's navsim-path cuboid.
TRAFFIC_LIGHT_DIMS = (0.5, 0.5, 1.0)

STATES = ("red", "yellow", "green", "unknown")

# Hue bands in OpenCV's 0-179 convention. Red wraps around the end of the
# circle, hence two bands. The bands deliberately leave gaps (95-170 = blue /
# violet): pixels there are background leaking through the mask, not a lamp,
# and counting them towards the total is what makes a mask that is mostly sky
# come back "unknown" rather than being forced into a colour.
_HUE_BANDS = {
    "red": ((0, 12), (168, 180)),
    "yellow": ((13, 36),),
    "green": ((37, 95),),
}

# Only the brightest pixels of the mask are candidate lamp pixels; the housing
# itself is dark and its (near-black, unsaturated) pixels carry no colour
# evidence. The threshold is relative to the mask's own peak brightness so it
# survives both a night frame and an overexposed daylight one, with an absolute
# floor so that a housing with *no* lit lamp doesn't promote its own dark
# pixels to "lamp".
LIT_VALUE_FRACTION = 0.6
MIN_LIT_VALUE = 60

# A lamp lens is strongly coloured; anything washed out is either the housing,
# the sky, or an overexposed core whose hue is meaningless.
MIN_LIT_SATURATION = 50

# Reject if the winning band holds less than this fraction of the in-band
# weight (an ambiguous mask, e.g. a red lamp with a green lamp of the next
# light behind it), or if the total in-band weight is below the floor (a mask
# with no convincingly lit, coloured pixels at all -- an unlit or occluded
# light).
MIN_STATE_FRACTION = 0.5
MIN_STATE_WEIGHT = 0.15


def is_traffic_light(category: str) -> bool:
    """True for the detection categories that name a traffic light.

    Matched loosely because the category string is whatever phrase
    GroundingDINO returned for the box, which is not guaranteed to be the
    prompt term verbatim -- it can come back split or partial (e.g. "traffic"
    alone) depending on how the prompt tokenised.
    """
    category = category.lower()
    return "traffic light" in category or category.strip() in ("traffic", "trafficlight")


def classify_state(image_bgr: np.ndarray, mask: np.ndarray) -> str:
    """Reads the lit state of the traffic light covered by `mask`.

    :param image_bgr: the full frame, BGR uint8 (as cv2.imread returns it)
    :param mask: boolean mask of the traffic light, same HxW as image_bgr
    :return: one of STATES; "unknown" when no lamp is convincingly lit, which
        the renderer draws in white rather than guessing a colour.
    """
    pixels = image_bgr[mask]
    if pixels.size == 0:
        return "unknown"

    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hue, saturation, value = hsv[:, 0].astype(np.int32), hsv[:, 1], hsv[:, 2]

    lit = (value >= max(LIT_VALUE_FRACTION * int(value.max()), MIN_LIT_VALUE)) & \
          (saturation >= MIN_LIT_SATURATION)
    if not lit.any():
        return "unknown"

    # Weight by saturation*value so a vivid, bright lamp pixel outvotes a dim
    # or washed-out one instead of every lit pixel counting the same.
    weights = (saturation[lit] / 255.0) * (value[lit] / 255.0)
    hue = hue[lit]
    scores = {
        state: float(weights[np.any([(hue >= lo) & (hue <= hi) for lo, hi in bands], axis=0)].sum())
        for state, bands in _HUE_BANDS.items()
    }

    total = sum(scores.values())
    best = max(scores, key=scores.get)
    if total < MIN_STATE_WEIGHT or scores[best] < MIN_STATE_FRACTION * total:
        return "unknown"
    return best
