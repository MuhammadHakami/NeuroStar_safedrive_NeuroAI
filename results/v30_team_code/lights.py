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
