"""Traffic-light colour from a detector box: the lit third of the housing against the other two.

Absolute colour limits failed on fog and on yellow housings (198, 204); the contrast between the thirds of one box does not.
"""
import numpy as np

TRAFFIC_LIGHT = 10   # COCO label


def light_colour(frame: np.ndarray, box) -> str:
    """frame: HxWx3 uint8 RGB; box: x1, y1, x2, y2. 'R', 'Y', 'G' or '' (unlit, sideways or too small)."""
    x1, y1, x2, y2 = (max(int(round(v)), 0) for v in box)
    crop = frame[y1:y2, x1:x2].astype(np.int32)
    h = len(crop)
    if h < 8 or h < 1.2 * (x2 - x1):
        return ""
    r, g, b = crop[..., 0], crop[..., 1], crop[..., 2]

    def thirds(a):
        return [float(np.percentile(a[i * h // 3:(i + 1) * h // 3], 96)) for i in range(3)]
    red, green, yellow = thirds(r - np.maximum(g, b)), thirds(np.minimum(g - r, g - b + 40)), thirds(np.minimum(r, g) - b)
    top, middle, _ = thirds(crop.max(-1))
    if red[0] - max(red[1:]) >= 15 and red[0] > green[2] and max(green[1:]) - green[0] < 15:
        return "R"
    if max(green[1:]) - green[0] >= 18:
        return "G"
    return "Y" if max(yellow[1:]) - yellow[0] >= 25 and middle >= top + 20 else ""


def colours_ahead(frame: np.ndarray, found: list) -> list:
    """found: (label, x1, y1, x2, y2). The colour read from every traffic light box."""
    return [light_colour(frame, d[1:]) for d in found if d[0] == TRAFFIC_LIGHT]


def own_light(frame: np.ndarray, found: list, band: float = 0.12) -> str:
    """'R' or 'G': the lit light nearest to the image's centre column, within `band` of the width; '' if none is lit there.
    The ego drives at its own signal head; the heads of the other approaches stand to the sides and show another phase.
    Ground truth (ego's own light, one look a second, scratchpad lights_eval.py), 204 (l1): 51 red looks read R / G / nothing =
    18 / 30 / 3 with "some red and no green anywhere", 35 / 0 / 16 with this; 27 green looks 8 / 19 / 0 -> 3 / 19 / 5. 104 (4 runs):
    17 of 17 green looks read green by both. 198 (4 runs, 85 looks): no lit light in the band at all (the old rule stays in charge)."""
    w = frame.shape[1]
    lit = [(abs((d[1] + d[3]) / 2.0 / w - 0.5), c) for d in found if d[0] == TRAFFIC_LIGHT for c in [light_colour(frame, d[1:5])] if c in ("R", "G")]
    return min((q for q in lit if q[0] <= band), default=(0.0, ""))[1]


HEAD_M, OWN_LANE_M, OWN_MAX_TURN = 1.0, (-5.0, 3.5), 1.2     # m: height of a three-lamp housing; side corridor; rad turned
# A signal head hangs above the camera; a "traffic light" box that reads a colour at or below it is a lamp of a car or a sign.
# Height of the box's centre over the camera at the range its own height gives (analysis/cache/lights.pkl, boxes that read a colour):
# the heads of six junctions with mast arms 2.3-5.8 m (1st-95th percentile); a junction WITHOUT lights for the ego: 464 boxes, all
# -7.5 to -0.9 m (its veto ran 90 s on their "red"); pole-mounted heads of a small town 0.5-0.9 m, where a box 4 m ahead, 0.5-0.9 m
# up, read green on 92 of 448 looks at a red. LIGHT_ABOVE_M: any light that is read; OWN_ABOVE_M: one taken for the ego's own.
LIGHT_ABOVE_M, OWN_ABOVE_M = 0.3, 1.0


def head_above(box, image_h: int) -> float:
    """m the centre of a traffic-light box (x1, y1, x2, y2) lies above the camera, at the range its height gives (the focal length cancels)."""
    return (image_h / 2.0 - (box[1] + box[3]) / 2.0) * HEAD_M / max(box[3] - box[1], 1.0)


def lights_above(found: list, image_h: int) -> list:
    """found without the traffic-light boxes that do not hang LIGHT_ABOVE_M above the camera."""
    return [d for d in found if d[0] != TRAFFIC_LIGHT or head_above(d[1:5], image_h) >= LIGHT_ABOVE_M]


def own_light_far(frame: np.ndarray, found: list, turned: float, focal: float) -> str:
    """'R', 'Y', 'G' or '': the lit head in the ego's corridor that is FARTHEST away; found: (label, x1, y1, x2, y2[, score]).
    The ego's own heads hang beyond the junction, facing it; the cross street's hang inside the junction, over the lanes they serve,
    and show the other phase. Range from the housing's height in the image (HEAD_M), side offset along the approach axis (image
    bearing + `turned`, the heading change since the approach, positive to the right), within OWN_LANE_M of the ego's line.
    Why (analysis/light_eval.py: 7 recordings, 4993 looks of a slow ego with the true state of the light it stands at; looks within
    1.6 s of a change left out): `own_light` (nearest the image's centre column, detector score >= 0.3) read RED on 34 of 81 looks at
    its own green on a right turn: the own head, 15-20 m off and 21 px tall, scored below 0.3 or left the band as the ego turned in,
    and the cross street's head 3 m to the side took its place; the ego stood through its green phases and the veto's patience ended
    in a red. This rule: 8 of 81 (green read on 71), red read on 330 of 354 looks at its red (290), all junctions: green read on
    89 % of the green looks (82 %), red on 56 % of the red ones (45 %); a green on a red look 7 times in 2470, never 3 in a row."""
    w, lit = frame.shape[1], []
    if abs(turned) > OWN_MAX_TURN:
        return ""
    for d in found:
        if d[0] != TRAFFIC_LIGHT:
            continue
        colour = light_colour(frame, d[1:5]) if head_above(d[1:5], frame.shape[0]) >= OWN_ABOVE_M else ""
        if colour:
            dist, angle = focal * HEAD_M / max(d[4] - d[2], 1.0), np.arctan(((d[1] + d[3]) / 2.0 - w / 2.0) / focal) + turned
            if OWN_LANE_M[0] < dist * np.sin(angle) < OWN_LANE_M[1]:
                lit.append((dist * np.cos(angle), colour))
    return max(lit, default=(0.0, ""))[1]


def red_ahead(frame: np.ndarray, found: list) -> bool:
    """Some light reads red and none reads green."""
    colours = colours_ahead(frame, found)
    return "R" in colours and "G" not in colours


LIGHT_K, LIGHT_F, LIGHT_SCORE = 4, 14, 0.1


def light_tokens(frame: np.ndarray, found: list) -> np.ndarray:
    """[LIGHT_K, LIGHT_F] for the head's memory: where each traffic-light box is and the colour of its three thirds, tallest first.
    No colour is decided here: the head learns the read, and how long to remember it, from the expert's lights (tools/light_tokens.py)."""
    H, W = frame.shape[:2]
    out = np.zeros((LIGHT_K, LIGHT_F), np.float32)
    boxes = sorted((d for d in found if d[0] == TRAFFIC_LIGHT), key=lambda d: d[2] - d[4])[:LIGHT_K]
    for k, (_, x1, y1, x2, y2) in enumerate(d[:5] for d in boxes):
        crop = frame[max(int(y1), 0):int(y2) + 1, max(int(x1), 0):int(x2) + 1].astype(np.float32) / 255
        if crop.shape[0] < 3 or crop.shape[1] < 1:
            continue
        thirds = []
        for part in np.array_split(crop, 3):
            px = part.reshape(-1, 3)
            thirds += list(px[px.max(1) >= np.quantile(px.max(1), 0.8)].mean(0))     # the lit lamp, not the housing
        out[k] = [(x1 + x2) / 2 / W, (y1 + y2) / 2 / H, 10 * (x2 - x1) / W, 10 * (y2 - y1) / H, *thirds, 1.0]
    return out


if __name__ == "__main__":
    def head(lit, colour):
        im = np.full((60, 40, 3), 200, np.uint8)
        im[12:48, 12:28] = (60, 55, 40)
        im[14 + 12 * lit:22 + 12 * lit, 16:24] = colour
        return im
    box = (12, 12, 28, 48)
    assert [light_colour(head(i, c), box) for i, c in enumerate([(230, 120, 110), (250, 220, 60), (70, 235, 120)])] == ["R", "Y", "G"]
    assert light_colour(head(0, (60, 55, 40)), box) == ""
    assert red_ahead(head(0, (230, 120, 110)), [(10, *box)]) and not red_ahead(head(0, (230, 120, 110)), [(3, *box)])
    t = light_tokens(np.pad(head(0, (230, 120, 110)), ((0, 0), (0, 0), (0, 0))), [(10, *box), (3, *box)])
    assert t.shape == (LIGHT_K, LIGHT_F) and t[0, -1] == 1 and not t[1:].any() and t[0, 4] > t[0, 5] + 0.3 and t[0, 7] < 0.4      # one light, its top third red
    print("lights ok")
    # dev89: the lit light straight ahead is the ego's; a green far to the left belongs to another approach
    scene = np.full((512, 1024, 3), 200, np.uint8)
    scene[100:160, 458:498], scene[100:160, 300:340] = head(0, (230, 120, 110)), head(2, (70, 235, 120))      # red at x 0.47, green at x 0.31
    ahead, left = (TRAFFIC_LIGHT, 470, 112, 486, 148), (TRAFFIC_LIGHT, 312, 112, 328, 148)
    assert [light_colour(scene, b[1:]) for b in (ahead, left)] == ["R", "G"]
    assert own_light(scene, [left, ahead]) == "R" and own_light(scene, [left]) == "" and own_light(scene, []) == ""
    print("own light: the lit light straight ahead is read, one to the side is not")
    # dev200: the own head hangs beyond the junction: far (small) and near the ego's line; the cross street's is nearer and 3 m aside
    f = 1024 / (2 * np.tan(np.radians(55.0)))
    scene = np.full((512, 1024, 3), 200, np.uint8)
    scene[150:170, 466:474], scene[120:160, 592:608] = head(2, (70, 235, 120))[10:50:2, 10:30:2][:20, :8], head(0, (230, 120, 110))[10:50, 12:28]
    far_own, near_cross = (TRAFFIC_LIGHT, 466, 150, 474, 170, 0.2), (TRAFFIC_LIGHT, 592, 120, 608, 160, 0.9)     # 18 m ahead / 9 m ahead, 2.2 m right
    assert [light_colour(scene, b[1:5]) for b in (far_own, near_cross)] == ["G", "R"], [light_colour(scene, b[1:5]) for b in (far_own, near_cross)]
    assert own_light_far(scene, [near_cross, far_own], 0.0, f) == "G" and own_light_far(scene, [near_cross], 0.0, f) == "R"
    assert own_light_far(scene, [near_cross], 0.5, f) == "" and own_light_far(scene, [near_cross, far_own], 1.5, f) == ""      # 5 m aside once turned 0.5 rad; no read past OWN_MAX_TURN
    tail_lamp = (TRAFFIC_LIGHT, 592, 300, 608, 340, 0.9)        # the same box below the horizon: a lamp on a car, no signal head
    assert head_above(near_cross[1:5], 512) > 2.5 and head_above(tail_lamp[1:5], 512) < 0 and lights_above([tail_lamp, near_cross, (3, 0, 0, 9, 9)], 512) == [near_cross, (3, 0, 0, 9, 9)]
    print("own light, far rule: of the lit heads near the ego's line the farthest is read")
