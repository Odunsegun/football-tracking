"""A compact video overlay for the 1600 by 900 Spain–France broadcast."""

from collections import deque

import cv2
import numpy as np

from utils import get_center_of_bbox, get_foot_position

NAVY = (34, 23, 11)
WHITE = (254, 249, 245)
RED = (58, 43, 210)
CYAN = (245, 226, 71)
LIME = (107, 251, 162)
GOLD = (66, 201, 255)
MUTED = (199, 179, 157)
AA = cv2.LINE_AA
FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(image, text, x, y, colour=WHITE, size=0.8, weight=2):
    cv2.putText(image, text, (x, y), FONT, size, colour, weight, AA)


def capsule(image, x, y, radius, span, colour):
    for end in (x - span, x + span):
        cv2.circle(image, (end, y), radius, colour, -1, AA)
    cv2.rectangle(image, (x - span, y - radius), (x + span, y + radius), colour, -1)


def draw_player(image, track_id, player, palette):
    box = player["bbox"]
    x, y = get_foot_position(box)
    ink = palette[player["team"]]
    owner = player.get("has_ball", False)
    rim = CYAN if owner else ink
    r = max(18, min(46, int((box[2] - box[0]) * 0.64)))
    for colour, width in ((NAVY, 6), (rim, 3)):
        cv2.ellipse(image, (x, y), (r, r // 4), 0, -22, 202, colour, width, AA)
    if owner:
        top = int(box[1]) - 6
        points = np.array([[x - 14, top - 20], [x + 14, top - 20], [x, top]])
        cv2.fillConvexPoly(image, points, CYAN, AA)
        cv2.polylines(image, [points], True, NAVY, 2, AA)

    number = str(track_id)
    (width, height), _ = cv2.getTextSize(number, FONT, 0.71, 2)
    span = max(7, width // 2 - 2)
    cx = min(max(x, span + 18), image.shape[1] - span - 18)
    cy = min(y + 26, image.shape[0] - 18)
    capsule(image, cx, cy, 17, span, NAVY)
    capsule(image, cx, cy, 15, span, ink)
    label(image, number, cx - width // 2, cy + height // 2, NAVY if ink == WHITE else WHITE, 0.71)


def draw_ball(image, trail, observed):
    colour = LIME if observed else GOLD
    for i, point in enumerate(list(trail)[:-1]):
        cv2.circle(image, point, 2 + i // 3, colour, -1, AA)
    center = trail[-1]
    cv2.circle(image, center, 16, NAVY, 6, AA)
    if observed:
        cv2.circle(image, center, 16, colour, 4, AA)
    else:
        for angle in range(0, 360, 60):
            cv2.ellipse(image, center, (16, 16), 0, angle, angle + 40, GOLD, 4, AA)


def draw_panel(panel, counts, owner, observed, red_team):
    panel[:] = NAVY
    total = int(counts[1] + counts[2])
    share = counts[red_team] / total if total else 0
    label(panel, "POSSESSION", 34, 59, MUTED, 0.71)
    label(panel, f"{share:.1%}" if total else "--", 217, 61, WHITE, 0.95)
    cv2.rectangle(panel, (348, 42), (689, 56), WHITE if total else MUTED, -1)
    if share:
        cv2.rectangle(panel, (348, 42), (347 + round(342 * share), 56), RED, -1)
    label(panel, f"{1-share:.1%}" if total else "--", 716, 61, WHITE, 0.95)
    for x in (872, 1202):
        cv2.line(panel, (x, 26), (x, 74), (81, 63, 48), 2)
    label(panel, "OWNER", 920, 59, MUTED, 0.71)
    label(panel, f"#{owner}" if owner is not None else "--", 1040, 62, CYAN, 1.0, 2)
    label(panel, "BALL", 1252, 59, MUTED, 0.71)
    label(panel, "Detected" if observed else "Estimated", 1350, 61, LIME if observed else GOLD, 0.98)


def render_presentation(frames, tracks, control, observed, team_colours):
    """Draw the visible owner and ball provenance using the existing assignments."""
    # The sample features red and white kits. Keep their display order fixed
    # even if K-means exchanges the two cluster indices.
    red_team = max((1, 2), key=lambda k: team_colours[k][2] - team_colours[k][1])
    palette = {red_team: RED, 3 - red_team: WHITE}
    counts = np.zeros(3, dtype=int)
    trail = deque(maxlen=10)
    for i, frame in enumerate(frames):
        if frame.shape[:2] != (900, 1600):
            raise ValueError("Presentation mode is calibrated for the 1600 x 900 sample.")
        owner = None
        for track_id, player in tracks["players"][i].items():
            draw_player(frame, track_id, player, palette)
            if player.get("has_ball"):
                owner = track_id
        for referee in tracks["referees"][i].values():
            x, y = get_foot_position(referee["bbox"])
            cv2.ellipse(frame, (x, y), (23, 7), 0, -20, 200, GOLD, 3, AA)
        trail.append(get_center_of_bbox(tracks["ball"][i][1]["bbox"]))
        draw_ball(frame, trail, observed[i])
        counts[control[i]] += 1
        output = cv2.copyMakeBorder(frame, 0, 100, 0, 0, cv2.BORDER_CONSTANT, value=NAVY)
        draw_panel(output[900:], counts, owner, observed[i], red_team)
        frames[i] = output
