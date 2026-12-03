"""What the model's single forward frame does not give: vehicles from the side, and distances.

The model sees one forward frame: a car on the crossing road is outside its view until it is in
the junction, and its speed is never visible. A driver looks left and right before entering; this
module does the same with a stock detector (torchvision Faster R-CNN, COCO weights) on two side
cameras and a few frames of box history.

    python team_code/cross_traffic.py      # self-check of the motion test (no GPU, no simulator)
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

VEHICLE_LABELS = (2, 3, 4, 6, 8)  # COCO: bicycle, car, motorcycle, bus, truck
PERSON, TRAFFIC_LIGHT = 1, 10
# id: (x, y, z, yaw deg, width, height, fov deg, side). side: image direction of the ego's front (+1 = right).
SIDE_CAMERAS = {"rgb_left": (1.8, -0.8, 1.8, -80.0, 800, 320, 60.0, +1),
                "rgb_right": (1.8, 0.8, 1.8, 80.0, 800, 320, 60.0, -1)}


def focal_px(width: int, fov_deg: float) -> float:
    return width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))


class Approaching:
    """One camera: is a vehicle about to cross in front of the ego?

    A box counts when, over the last FRAMES frames, it grows as fast as a vehicle that arrives within
    1 / MIN_GROWTH seconds (growth of the width = closing speed / range) and its bearing moves towards the
    ego's front. Image speed alone does not do: a car at 4 m/s 16 m away moves faster in the image than a
    truck at 16.6 m/s 38 m away (d3: holds in 68 % of the ticks at a busy junction).

    Box centres are stored with the ego's own rotation taken out (a yaw of d rad to the right shifts
    the image content f*d px to the left). The ego's forward motion needs no correction: it moves
    standing objects to the rear, away from the direction tested.
    ponytail: nearest-centre matching of boxes between frames; a real tracker if vehicles overlap often.
    """
    FRAMES = 10       # 0.5 s at 20 Hz
    DT = 0.05
    # Route 16, 300 s at a busy junction against ground truth (17,000 boxes): junction traffic at 2-4 m/s grows by
    # 0.1-0.3 /s (95th percentile 0.6) and turns by 12-52 px/s; the truck that takes the priority (16.6 m/s from
    # 38 m) grows by 1.0 /s and turns by 125-250 px/s. With the limits below: truck seen 0.5-0.7 s after its
    # start, no other alarm in the 300 s.
    MIN_GROWTH = 0.5              # 1/s: arrival within 2 s
    MIN_TURN = math.radians(8.0)  # rad/s of bearing towards the ego's front (100 px/s at f = 693 px)
    MIN_WIDTH = 25.0              # px: the width of a smaller box is too noisy to measure growth
    MAX_MISSES = 2
    # dev47, right camera only (FAST_SIDE): a box that grows as fast as a vehicle that is here within 1 / FAST_GROWTH s over FAST_FRAMES
    # frames is about to cross, whatever its bearing does. 47 (z22, ground truth): the fire truck comes from the right at 17 m/s behind
    # a corn field, in view from 2.5 s before the hit, when the ego is already 1 s into its left turn; the ego turns away from it, so its
    # bearing moves to the REAR and the test above never fires (detector score 0.94 on it). The growth alone fires 2.2-2.4 s before the
    # hit, and not once in 45 s / 75 s / 10 s of the right camera on d2:47, z22:16 and z22:47 before it (tools/probes/side_fast.py). The
    # left camera fires on every slow car of the cross road (22.8-27.9 s of z22:47), so it keeps the bearing test.
    FAST_SIDE, FAST_FRAMES, FAST_GROWTH, FAST_WIDTH = -1, 5, 0.8, 30.0
    FAST_YAW, FAST_IMAGE_W = 80.0, 800      # deg to the side, px: the side cameras (SIDE_CAMERAS)
    # dev205: the growth is the least-squares rate of the box HEIGHT over the window, with no jump beyond STEP_RATIO from frame to frame
    # in it and a width that does not shrink (`_grown`); before: the width at the window's end over the width at its start.
    # Why (f2, dev204, ground truth + frames): at the left turn of 208 (rain) the gate opened 20 times and 19 of the starts were stopped
    # 0.15-0.5 s later by this alarm from the right camera, which showed a car park and no moving vehicle: boxes of standing cars that
    # merge, split and change width from frame to frame. Each stopped start moved and turned the ego a little further into the
    # junction; the last was restarted by the commit in front of an oncoming car (60). The alarm's hold ran for 64-100 % of the stand
    # at 10, 197, 208, 215 and 218. A vehicle that comes at the camera grows in height as in width, and its height is not cut by what
    # stands in front of it (47: the fire truck behind the field, width 99-105-68-104-81-116 px, height 74-78-81-96-91-107).
    # Replay on 17 recorded drives against ground truth (analysis/side_eval.py): alarm ticks with no vehicle about to cross 548 -> 82
    # of 35,763 at a stand and 33 -> 7 of 916 at a start; vehicles about to cross caught 26 -> 26 of 39, the first alarm on the fire
    # truck of 47 1.7 / 1.8 -> 1.8 / 1.9 s before it is there, on the truck of 16 1.5-1.8 -> 1.5 s, on the red-light runner of 194
    # 0.9 -> 0.8-0.9 s.
    STEP_RATIO = 1.25
    # dev206: ... and the growth-alone alarm takes a box of FAST_HEIGHT px or more: a vehicle that is here within 1 / FAST_GROWTH s
    # (1.25 s) is that near (a car 1.4 m high is 50 px at 19 m, 15.5 m/s away; the fire truck of 47 is 74 px when it comes into
    # view). r1 (dev204 build, 208 recorded at every tick): with dev205's rate 58 alarm ticks were left at the stand, all from this
    # rule and all on two parked cars 30-35 m away whose boxes merge and split in the rain (heights 34-36 <-> 41-47 px, one jump of
    # 15-20 %, below STEP_RATIO); they would still have stopped 10 of the 18 starts. With the limit: 9 ticks. The 17 drives with
    # ground truth: caught 26 of 39 as before, each with the same lead (47: 1.8 / 1.9 s, 16: 1.5 s, 194: 0.8-0.9 s, 197: 19 of 20).
    FAST_HEIGHT = 50.0
    # dev208: a box at least BIG_HEIGHT px high in every frame of the window is read by its width at the window's end over the width at
    # its start, as before dev205 (jumps count). Why (t8, dev207 build, 47 driven four times with the side cameras recorded, and f4):
    # 100, 60, 60, 100 and 60, against 100 in 8 of the 10 drives before dev205. The fire truck comes into the right camera 1 s before
    # the ego must brake (20 ticks after the start, 70-85 px high, the ego at 6.7 m/s), a speed-limit sign hides it for 2-4 frames
    # (box 45-56 px wide or none) and it is whole again 6 frames before the turn passes CAUTION_TURNED_RAD and the check ends. In
    # those 6 frames its box WIDENS (r2: 101-96-107-116-120-125 px, as it comes on and turns its side to the camera; r3: 60 px half
    # hidden -> 98) while its height stays in the noise (r2: 104-93-95-99-100-99 px), so dev205's rate of the height, which also rules
    # a jump out, stayed silent in both drives that ended in the collision. Replay on the four drives (analysis/side_47.py, first
    # alarm tick, the ego's turn not taken out: the compass was not logged before dev208): before dev205 1473 / 2223 / 2356 / 2333,
    # dev207 1485 / none / none / 2333, with this limit 1473 / 2223 / 2356 / 2334. The boxes of parked cars that merge and split
    # (208, r1) are 34-47 px high and stay with dev205's rate: 9 alarm ticks at the stand of 208 as in dev207 (378 before dev205).
    # The 17 drives with ground truth (analysis/side_eval.py): alarm ticks with no vehicle about to cross 548 (before dev205) -> 35
    # (dev207) -> 85 of 35,763 at a stand and 33 -> 0 -> 3 of 916 at a start; caught 26 of 39 in all three.
    BIG_HEIGHT = 65.0

    def __init__(self, side: int, focal: float):
        self.side, self.focal = side, focal
        self.turned = 0.0   # rad to the right since the start
        self.tracks = []    # [deque of (corrected centre, width), misses]
        self.fast = []      # the same without the yaw correction and with a wide match: [deque of (centre, width), misses]

    def update(self, boxes: list, yaw_step: float) -> bool:
        """boxes: (centre u, width) of the vehicles in this frame; yaw_step: rad to the right since the last frame."""
        boxes = [(b[0], b[1], b[2] if len(b) > 2 else b[1]) for b in boxes]      # (centre u, width, height); no height given: the width's
        self.turned += yaw_step
        fast = self._fast(boxes) if self.side == self.FAST_SIDE else False
        free = [(u + self.focal * self.turned, w, h) for u, w, h in boxes]
        for track in self.tracks:
            last_u, width, _ = track[0][-1]
            near = min(free, key=lambda b: abs(b[0] - last_u), default=None)
            if near is not None and abs(near[0] - last_u) < max(width, 30.0) and 0.6 < near[1] / width < 1.6:
                free.remove(near)
                track[0].append(near)
                track[1] = 0
            else:
                track[1] += 1
        self.tracks = [t for t in self.tracks if t[1] <= self.MAX_MISSES] + [[deque([b], maxlen=self.FRAMES + 1), 0] for b in free]
        span = self.FRAMES * self.DT
        for hist, misses in self.tracks:
            if (misses == 0 and len(hist) > self.FRAMES and hist[-1][1] >= self.MIN_WIDTH
                    and self._grown([q[1] for q in hist], [q[2] for q in hist]) >= self.MIN_GROWTH
                    and self.side * (hist[-1][0] - hist[0][0]) >= self.MIN_TURN * self.focal * span):
                return True
        return fast

    def _grown(self, widths: list, heights: list) -> float:
        """See STEP_RATIO: the rate (1/s) a box grew at over its window; -1 where it is no vehicle that comes."""
        ticks, hs = np.arange(len(heights)) * self.DT, np.log(heights)
        if np.abs(np.diff(hs)).max() > math.log(self.STEP_RATIO) or np.polyfit(ticks, np.log(widths), 1)[0] < 0.0:
            return -1.0
        return float(np.polyfit(ticks, hs, 1)[0])

    def _fast(self, boxes: list) -> bool:
        """Growth beyond what the ego's own motion gives a standing object: one at bearing t that drifts to the rear at w rad/s grows by
        w / tan(t) per second (both come from the ego's speed over its range)."""
        free = [(u, w, u + self.focal * self.turned, h) for u, w, h in boxes]
        for track in self.fast:
            u, w = track[0][-1][:2]
            near = min(free, key=lambda q: abs(q[0] - u), default=None)
            if near is not None and abs(near[0] - u) < max(2.0 * w, 60.0) and 0.6 < near[1] / w < 1.8:
                free.remove(near)
                track[0].append(near)
                track[1] = 0
            else:
                track[1] += 1
        self.fast = [t for t in self.fast if t[1] <= self.MAX_MISSES] + [[deque([q], maxlen=self.FAST_FRAMES + 1), 0] for q in free]
        span = self.FAST_FRAMES * self.DT
        for hist, misses in self.fast:
            c0, (u1, w1, c1) = hist[0][2], hist[-1][:3]
            if misses or len(hist) <= self.FAST_FRAMES or w1 < self.FAST_WIDTH or hist[-1][3] < self.FAST_HEIGHT:
                continue
            bearing = min(max(math.radians(self.FAST_YAW) - self.side * math.atan((u1 - self.FAST_IMAGE_W / 2.0) / self.focal), math.radians(20.0)), math.radians(160.0))
            rear = max(-self.side * (c1 - c0) / self.focal / span, 0.0)         # rad/s to the rear, the ego's own turning taken out
            grown = (math.log(w1 / hist[0][1]) / span if min(q[3] for q in hist) >= self.BIG_HEIGHT       # dev208: see BIG_HEIGHT
                     else self._grown([q[1] for q in hist], [q[3] for q in hist]))
            if grown - max(rear / math.tan(bearing), 0.0) >= self.FAST_GROWTH:
                return True
        return False


class Oncoming:
    """Front camera: is a vehicle ahead coming at the ego, and here within MAX_ARRIVAL_S?

    Range from the box bottom (see `gap_ahead`), closing speed = growth of the box width x range; the ego's
    own speed is taken out, so a car that stands ahead of a rolling ego is no alarm.
    Route 198 (d6, fog): the car that hit the turning ego came head-on at 8.6 m/s and was detected from 26 m.
    Against ground truth on five recordings (tele camera, 5 s): alarm in 93-97 % of the frames with an oncoming car
    less than 3.5 s away in clear weather (104, 215), 36-52 % in fog (198), 0-20 % with none within 8 s; cars
    5-8 s away also raise it in 14-65 % of the frames.
    """
    FRAMES, DT = 10, 0.05   # 0.5 s at 20 Hz
    MIN_WIDTH = 25.0        # px
    MIN_SPEED = 3.0         # m/s towards the ego
    MAX_ARRIVAL_S = 5.0     # a left turn from a standstill needs about 3 s to clear the oncoming lane
    MAX_MISSES = 2
    # dev39: a box that STOOD in the image while the ego stands is no arrival. 172 (l1, y2, y3; ground truth): the oncoming lane was free
    # (no car within 8 s) in 91-96 % of 165-234 s behind the accident, and the 6 s / 2 s pass gate opened in 3 % / never / never of it:
    # the detector's boxes of the standing vehicles change size from frame to frame and read as arrivals. With the boxes masked that a box
    # overlapped (IoU > MASK_IOU) in MASK_SHARE of the last MASK_TICKS frames: open 76 / 23 / 40 % of the stand, 54 openings, all with the
    # next car at least 8 s away, the first after 31 / 73 / 25 s. Left-turn gate on 7 junction recordings: openings 20 -> 23, false 1 -> 1,
    # closed in 3837 of 3860 frames with a car < 3.5 s away, as before (tools/probes/pass_gate.py, scratchpad mask_junction.py).
    MASK_TICKS, MASK_SHARE, MASK_IOU, MASK_SPEED = 100, 0.6, 0.5, 0.3
    # dev55: `kin` = range / closing speed of the NEAREST vehicle in the oncoming corridor: range from the box bottom on the ground plane,
    # closing speed from a line through that range over KIN_BASE samples (one every KIN_EVERY ticks), at least KIN_FLOOR m/s; a car just
    # seen nearer than KIN_NEW_M counts with KIN_NEW_SPEED, a box cut by the image's bottom or left edge is "here". Why: the oncoming
    # cars at junctions queue and crawl 20-60 m away, and the width-growth arrival reads 0.5-2 s from them (box jitter, tracks that
    # change cars), so the left-turn gate stood closed for 240 s (198, 216, 104; ground truth d2:10, d2:16: next car >= 6 s away in 97 %
    # of 100-150 s stands). Against ground truth on 7 recordings (tools/probes/kin_gate.py, 32 true gaps >= 4.5 s): the width-growth gate
    # catches 9 with 20 openings (1 false, < 3.5 s); kin >= 4.5 s held 1 s catches 18 with 43 openings (32 good, 6 false).
    KIN_LAT, KIN_EVERY, KIN_BASE, KIN_JUMP_M, KIN_FLOOR, KIN_NEW_M, KIN_NEW_SPEED = (-8.0, -1.0), 5, 4, 4.0, 3.0, 45.0, 10.0

    def __init__(self, focal: float, size: tuple, cam_z: float):
        self.focal, self.size, self.cam_z = focal, size, cam_z
        self.tracks = []   # [deque of (centre, width, bottom), misses]
        self.arrival = math.inf   # s until the nearest vehicle that comes at the ego is here (last update)
        self.past = deque(maxlen=self.MASK_TICKS)   # the boxes of the last frames the ego stood in, one (n, 4) array each
        self.kin, self.kin_hist, self.kin_tick = math.inf, [], 0   # see KIN_LAT

    def update(self, boxes: list, ego_speed: float) -> bool:
        """boxes: (x1, y1, x2, y2) of the vehicles in this frame."""
        w, h = self.size
        boxes = self._moving(boxes, ego_speed)
        if self.kin_tick % self.KIN_EVERY == 0:
            self.kin = self._kin(boxes)
        self.kin_tick += 1
        free = [((x1 + x2) / 2.0, x2 - x1, y2) for x1, _, x2, y2 in boxes
                if x1 > 2 and x2 < w - 2 and not (x2 - x1 > 0.3 * w and y2 > 0.94 * h)]  # whole boxes, not the bonnet
        for track in self.tracks:
            last_u, width, _ = track[0][-1]
            near = min(free, key=lambda b: abs(b[0] - last_u), default=None)
            if near is not None and abs(near[0] - last_u) < max(width, 30.0) and 0.6 < near[1] / width < 1.6:
                free.remove(near)
                track[0].append(near)
                track[1] = 0
            else:
                track[1] += 1
        self.tracks = [t for t in self.tracks if t[1] <= self.MAX_MISSES] + [[deque([b], maxlen=self.FRAMES + 1), 0] for b in free]
        arrival = math.inf
        for hist, misses in self.tracks:
            (_, w0, _), (_, w1, bottom) = hist[0], hist[-1]
            if misses or len(hist) <= self.FRAMES or w1 < self.MIN_WIDTH or w1 <= w0:
                continue
            distance = self.focal * self.cam_z / max(bottom - h / 2.0, 2.0)
            closing = math.log(w1 / w0) / (self.FRAMES * self.DT) * distance
            if closing - ego_speed >= self.MIN_SPEED:
                arrival = min(arrival, distance / closing)  # = 0.5 s / log(growth): no range needed
        self.arrival = arrival
        return arrival <= self.MAX_ARRIVAL_S

    def _kin(self, boxes: list) -> float:
        """s until the nearest vehicle in the oncoming corridor is here: its range / its closing speed (see KIN_LAT)."""
        w, h = self.size
        near = math.inf
        for x1, _, x2, y2 in boxes:
            if y2 - h / 2.0 < 2.0:
                continue
            r = self.focal * self.cam_z / (y2 - h / 2.0)
            lat = ((x1 + x2) / 2.0 - w / 2.0) * r / self.focal
            if (y2 >= h - 3 or x1 <= 2) and lat < self.KIN_LAT[1]:      # cut by the image: nearer than its bottom reads
                self.kin_hist = []
                return 0.0
            if x1 > 2 and x2 < w - 2 and self.KIN_LAT[0] < lat < self.KIN_LAT[1]:
                near = min(near, r)
        if not math.isfinite(near):
            self.kin_hist = []
            return 99.0
        if self.kin_hist and abs(near - self.kin_hist[-1]) > self.KIN_JUMP_M:      # another car is the nearest now
            self.kin_hist = []
        self.kin_hist = (self.kin_hist + [near])[-self.KIN_BASE:]
        if len(self.kin_hist) < 3:
            return near / (self.KIN_NEW_SPEED if near < self.KIN_NEW_M else self.KIN_FLOOR)
        closing = -np.polyfit(np.arange(len(self.kin_hist)) * self.KIN_EVERY * self.DT, self.kin_hist, 1)[0]
        return near / max(closing, self.KIN_FLOOR)

    def _moving(self, boxes: list, ego_speed: float) -> list:
        """The boxes without those that stood: only while the ego stands, and only once MASK_TICKS frames of that stand are known."""
        if abs(ego_speed) >= self.MASK_SPEED:
            self.past.clear()
            return boxes
        now = np.asarray(boxes, dtype=float).reshape(-1, 4)
        stood, full = np.zeros(len(now)), len(self.past) == self.past.maxlen
        if full and len(now):
            area = (now[:, 2] - now[:, 0]) * (now[:, 3] - now[:, 1])
            for old in self.past:
                if len(old):
                    inter = (np.clip(np.minimum(now[:, None, 2], old[None, :, 2]) - np.maximum(now[:, None, 0], old[None, :, 0]), 0.0, None)
                             * np.clip(np.minimum(now[:, None, 3], old[None, :, 3]) - np.maximum(now[:, None, 1], old[None, :, 1]), 0.0, None))
                    union = area[:, None] + ((old[:, 2] - old[:, 0]) * (old[:, 3] - old[:, 1]))[None, :] - inter
                    stood += (inter / np.maximum(union, 1e-9) > self.MASK_IOU).any(axis=1)
        self.past.append(now)
        return [b for b, n in zip(boxes, stood) if not (full and n >= self.MASK_SHARE * self.past.maxlen)]


class Looming(Oncoming):
    """`Oncoming`, with the arrival read from the growth of the WHOLE box: a vehicle that comes at the camera grows in width and in
    height at one rate while its bottom edge does not rise. The width alone also grows when a car drives into the image from the side,
    when the car that hid it moves off, and from frame to frame in the detector's boxes of small cars.

    Why (ground truth + saved frames, analysis/arrival_replay.py and arrival_frames.py): on the stand of a one-way road with traffic
    passing in the next lane, 250 of 1459 front ticks and 56 tele looks read an arrival within 6 s from width growth; 197 + 34 of them
    were boxes of cars driving AWAY (width +20 % in 0.5 s as the car beside it uncovered it, height -7 %, bottom rising), 50 no vehicle.
    The pass gate stood closed for its whole patience on them, and so did the start of a junction turn.
    The rate is the least-squares slope over the window (not its two end frames), the smaller of width and height.
    """
    EDGE = 6.0            # px: a box this close to the image's side is cut by it (the detector leaves 0-5 px)
    RISE_PX = 1.5         # px the bottom edge may rise over the window (box noise) on a vehicle that comes
    STEP_RATIO = 1.25     # from frame to frame at 20 Hz the same vehicle's box changes by less (15 m/s at 5 m: 1.15)
    LANE = None           # (from, to) m to the right of the camera axis, on the ground: only vehicles there (the rear camera's next lane)
    REAR = False          # rear view: the ego's own speed opens the range, it is not taken out
    REAR_MIN_SPEED = 1.5  # m/s a vehicle behind has to close with
    # dev203, rear view: ... and it has to have come to half the range it was first seen at (REAR_CLOSED: its foot that much further
    # below the horizon). f1 (dev202, saved rear frames, analysis/rear_replay.py), a two-way road lined with parked cars: 71 of 260
    # looks of the stand read "a car comes from behind in the next lane" off PARKED cars, their boxes growing in width, height and
    # foot (up to x1.7) as the car that had just passed the ego drove by in front of them and uncovered them; the start into a
    # "stream" was made on it, into the oncoming lane with a car 40 m ahead (172: 13.6). A parked car never comes nearer.
    REAR_CLOSED = 2.0
    why = None            # (u, width, height, bottom) at the window's start and end, of the track that gave the arrival
    # A pass takes the ego one lane to the side: only a vehicle whose foot lies in NEXT_LANE (m to the right of the camera axis, on the
    # ground) is in its way. Ground truth, a four-lane street: the oncoming cars two lanes over (6.0-9.1 m to the left) closed the gate
    # of a pass that only needs the ego's own side of the road. `arrival_near` is the arrival among those vehicles.
    NEXT_LANE, arrival_near = (-5.5, 2.5), math.inf
    nearest = math.inf    # m: range (box foot on the ground) of the nearest vehicle in LANE that did not stand; cut boxes count

    def update(self, boxes: list, ego_speed: float) -> bool:
        """boxes: (x1, y1, x2, y2) of the vehicles in this frame."""
        w, h = self.size
        boxes = self._moving(boxes, ego_speed)
        if self.kin_tick % self.KIN_EVERY == 0:
            self.kin = self._kin(boxes)
        self.kin_tick += 1
        free = [((x1 + x2) / 2.0, x2 - x1, y2, y2 - y1) for x1, y1, x2, y2 in boxes
                if x1 > self.EDGE and x2 < w - self.EDGE and not (x2 - x1 > 0.3 * w and y2 > 0.94 * h)]  # whole boxes, not the bonnet
        if self.LANE is not None:
            feet = [(max(y2 - h / 2.0, 2.0), (x1 + x2) / 2.0 - w / 2.0) for x1, _, x2, y2 in boxes]
            self.nearest = min((self.focal * self.cam_z / foot for foot, off in feet if self.LANE[0] < off * self.cam_z / foot < self.LANE[1]), default=math.inf)
        # the ego's own speed over the whole window: a box that grew while the ego still rolled is no arrival on the tick it stands
        self.speeds = (getattr(self, "speeds", []) + [abs(ego_speed)])[-(self.FRAMES + 1):]
        own = 0.0 if self.REAR else max(self.speeds)
        g = min(self.DT / 0.05, 2.0)        # frames further apart (a 5 Hz replay): wider gates
        for track in self.tracks:
            last_u, width, _, height = track[0][-1]
            near = min(free, key=lambda b: abs(b[0] - last_u), default=None)
            if (near is not None and abs(near[0] - last_u) < max(0.5 * g * width, 15.0 * g)
                    and max(near[1] / width, width / near[1], near[3] / height, height / near[3]) < self.STEP_RATIO ** g):
                free.remove(near)
                track[0].append(near)
                track[1] = 0
            else:
                track[1] += 1
        self.tracks = ([t for t in self.tracks if t[1] <= self.MAX_MISSES]
                       + [[deque([b], maxlen=self.FRAMES + 1), 0, max(b[2] - h / 2.0, 2.0)] for b in free])     # ..., its foot at first sight
        arrival = near = math.inf
        for hist, misses, foot0 in self.tracks:
            if misses or len(hist) <= self.FRAMES or hist[-1][1] < self.MIN_WIDTH:
                continue
            if self.REAR and max(hist[-1][2] - h / 2.0, 2.0) < self.REAR_CLOSED * foot0:
                continue
            u, width, bottom, height = (np.array(col, dtype=float) for col in zip(*hist))
            t = np.arange(len(hist)) * self.DT
            slope = lambda y: float(np.polyfit(t, y, 1)[0])
            rate = slope(np.log(width))
            if bottom[-1] < h - 3:          # the whole vehicle is in the image: its height has to grow with its width
                rate = min(rate, slope(np.log(height)))
            if rate <= 0.0 or slope(bottom) * t[-1] < -self.RISE_PX:
                continue
            foot = max(bottom[-1] - h / 2.0, 2.0)
            side = (u[-1] - w / 2.0) * self.cam_z / foot
            if self.LANE is not None and not self.LANE[0] < side < self.LANE[1]:
                continue
            closing = rate * self.focal * self.cam_z / foot
            if not ((closing >= self.REAR_MIN_SPEED) if self.REAR else (closing - own >= self.MIN_SPEED)):
                continue
            if self.NEXT_LANE[0] < side < self.NEXT_LANE[1]:
                near = min(near, 1.0 / rate)
            if 1.0 / rate < arrival:
                arrival = 1.0 / rate
                self.why = (round(float(u[0])), round(float(u[-1])), round(float(width[0])), round(float(width[-1])), round(float(height[0])),
                            round(float(height[-1])), round(float(bottom[0])), round(float(bottom[-1])))       # for the log: the track that read it
        self.arrival, self.arrival_near = arrival, near
        return arrival <= self.MAX_ARRIVAL_S


class Detector:
    """Stock vehicle detector (torchvision Faster R-CNN MobileNetV3, COCO weights). No training here."""

    def __init__(self, device: str = "cuda", score: float = 0.5):
        import torch
        import torchvision
        self.torch, self.score, self.device = torch, score, device
        self.model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT").eval().to(device)

    def detect(self, frames: list, score: float = None) -> list:
        """frames: HxWx3 uint8 RGB. Per frame, (label, x1, y1, x2, y2) of every object above the score limit."""
        with self.torch.no_grad():
            outs = self.model([self.torch.from_numpy(f).to(self.device).permute(2, 0, 1).float().div(255) for f in frames])
        return [[(int(label), *(float(v) for v in b)) for b, label, s in zip(o["boxes"], o["labels"], o["scores"])
                 if float(s) > (score or self.score)] for o in outs]

    def detect_scored(self, frames: list, score: float) -> list:
        """As `detect`, with the score as the last entry: (label, x1, y1, x2, y2, score)."""
        with self.torch.no_grad():
            outs = self.model([self.torch.from_numpy(f).to(self.device).permute(2, 0, 1).float().div(255) for f in frames])
        return [[(int(label), *(float(v) for v in b), float(sc)) for b, label, sc in zip(o["boxes"], o["labels"], o["scores"])
                 if float(sc) > score] for o in outs]

    def boxes(self, frames: list, score: float = None) -> list:
        """Per frame, the (x1, y1, x2, y2) of the vehicles in it."""
        return [[d[1:] for d in found if d[0] in VEHICLE_LABELS] for found in self.detect(frames, score)]


class CrossTraffic:
    """The motion test on the side cameras. `moving(frames, yaw_step)` -> a vehicle is about to cross."""
    # side cameras at night (47, ground truth): vehicles 20-50 m away seen in 0.44-0.56 of the frames at 0.5, 0.58-0.73 at 0.3;
    # alarm held in 2-3 % of the ticks without a threat (0 % at 0.5); day (16): unchanged
    SCORE = 0.3

    def __init__(self, detector: Detector):
        self.detector = detector
        self.cams = {name: Approaching(side, focal_px(w, fov)) for name, (*_, w, _, fov, side) in SIDE_CAMERAS.items()}

    def reset(self) -> None:
        for cam in self.cams.values():
            cam.tracks, cam.fast, cam.turned = [], [], 0.0

    def moving(self, frames: dict, yaw_step: float) -> bool:
        """frames: camera id -> HxWx3 uint8 RGB. True if a vehicle in any side camera is about to cross."""
        names = [n for n in self.cams if n in frames]
        self.fired = []       # dev87: the cameras that raised it, for the hold inside a turn (agent_track3._yield_to_cross_traffic)
        for name, boxes in zip(names, self.detector.boxes([frames[n] for n in names], self.SCORE)):
            if self.cams[name].update([((x1 + x2) / 2.0, x2 - x1, y2 - y1) for x1, y1, x2, y2 in boxes], yaw_step):  # every history is updated
                self.fired.append(name)
        return bool(self.fired)


def gap_ahead(boxes: list, path, focal: float, size: tuple, cam_x: float, cam_z: float,
              half_width: float = 1.1, bumper: float = 2.45, bonnet: float = 0.70, remembered: list = (), hits: list = None) -> float:
    """Free distance (m) from the ego's front bumper to the nearest vehicle on its path; inf if none.

    boxes: (x1, y1, x2, y2) px in the front camera (no pitch, optical axis at the image centre);
    path: (n, 2) m in the ego frame, x forward, y right. A box bottom is where the vehicle meets the
    road: depth = focal * camera height / (bottom - horizon). Measured against ground truth (1,500 boxes,
    route 16): estimate / true depth 0.92-1.01 from 5 to 15 m, 0.86-0.92 from 15 to 20 m (the near edge
    is seen, the centre is logged). The box is taken as a segment across the road at that depth.
    The bonnet hides the road closer than 3.1 m to the bumper (image rows below `bonnet` x height): a box
    that ends there cannot be ranged and is left to the model. Such boxes are also where the detector errs:
    the bonnet itself, and at night reflections on the wet road right ahead of it (v7: routes 64 and 70 held
    at a standstill for 300 s by boxes that all ended behind the bonnet line).
    ponytail: vehicles beyond the end of the path (about 20 m) are not seen: at more than 12 m/s the
    full stopping distance is not covered; extend the path or add the tele camera if that costs routes.
    """
    w, h = size
    pts = np.vstack([[0.0, 0.0], np.asarray(path, dtype=float)])
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    every = np.arange(0.0, along[-1] + 0.2, 0.2)
    pts = np.stack([np.interp(every, along, pts[:, 0]), np.interp(every, along, pts[:, 1])], axis=1)  # a point every 0.2 m
    best = math.inf
    near = lambda x, lo, hi: float(np.hypot(pts[:, 0] - x, pts[:, 1] - np.clip(pts[:, 1], lo, hi)).min()) < half_width
    for x, lo, hi in remembered:       # seen a moment ago, now behind the bonnet line
        if bumper - 0.5 < x < bumper + 3.6 and near(x, lo, hi):
            best = min(best, max(x - bumper, 0.0))
    for x1, _, x2, y2 in boxes:
        drop = y2 - h / 2.0
        if drop < 2.0 or y2 > bonnet * h:  # no ground contact in view: above the horizon, or behind the bonnet
            continue
        depth = focal * cam_z / drop
        x, lo, hi = depth + cam_x, (x1 - w / 2.0) / focal * depth, (x2 - w / 2.0) / focal * depth
        if x > bumper and near(x, lo, hi):     # path points to the segment
            best = min(best, x - bumper)
            if hits is not None:
                hits.append((x, lo, hi))
    return best


def light_colour(frame, box: tuple) -> str:
    """'red', 'green' or '' (dark, yellow, seen from behind, not a light): the lit lamp in a traffic-light box of
    an RGB frame. A light is upright with the red lamp in its top third and the green one in its bottom third;
    lit foliage behind a small box is green all over, and the yellow housings of the simulator's lights say nothing."""
    import cv2
    x1, y1, x2, y2 = (max(int(round(v)), 0) for v in box)
    if x2 - x1 < 4 or y2 - y1 < 1.5 * (x2 - x1):
        return ""
    hsv = cv2.cvtColor(np.ascontiguousarray(frame[y1:y2, x1:x2]), cv2.COLOR_RGB2HSV)
    hue, lit = hsv[..., 0], (hsv[..., 1] > 120) & (hsv[..., 2] > 160)
    third = max((y2 - y1) // 3, 1)
    red, green = lit & ((hue < 8) | (hue > 172)), lit & (hue >= 40) & (hue < 95)
    top_red, low_green = int(red[:third].sum()), int(green[-third:].sum())
    if top_red >= 4 and top_red >= 0.7 * red.sum() and green.sum() < top_red:
        return "red"
    if low_green >= 4 and low_green >= 0.7 * green.sum() and red.sum() < low_green:
        return "green"
    return ""


def safe_speed(gap: float, reaction_s: float = 0.3, brake: float = 5.0, margin: float = 2.0) -> float:
    """Fastest speed from which the ego still stops `margin` short of something `gap` m ahead that may stop dead:
    v * reaction + v^2 / (2 * brake) + margin = gap (proofs/SafeDrive.lean, `keeps_margin`)."""
    room = max(gap - margin, 0.0)
    return -brake * reaction_s + math.sqrt((brake * reaction_s) ** 2 + 2.0 * brake * room)


def demo() -> None:
    lane, cam = np.stack([np.arange(1.0, 21.0), np.zeros(20)], axis=1), (358.5, (1024, 512), -1.5, 2.0)
    assert abs(gap_ahead([], lane, *cam, remembered=[(4.0, -0.9, 0.9)]) - 1.55) < 1e-6      # below the bonnet line
    assert gap_ahead([], lane, *cam, remembered=[(4.0, 1.5, 3.0)]) == math.inf              # beside the path
    assert gap_ahead([], lane, *cam, remembered=[(9.0, -0.9, 0.9)]) == math.inf             # in plain view and not seen: gone

    def run(cam, boxes):
        return [cam.update([b], 0.0) for b in boxes]

    # a truck 38 m out that stands (box jitter of 1 px): no alarm
    right = Approaching(side=-1, focal=693.0)
    assert not any(run(right, [(289.0 + (i % 2), 98.0 + (i % 2)) for i in range(40)]))
    # it starts: 16.6 m/s towards the ego's road, 7 px a frame towards the front, 5 % wider a frame
    assert run(right, [(289.0 - 7.0 * i, 98.0 * 1.05 ** i) for i in range(1, 12)]) == [False] * 4 + [True] * 7  # 0.25 s (dev47: by its growth alone; dev208: a high box, by its two ends)
    # junction traffic 16 m away at 4 m/s: fast in the image (8 px a frame) but it grows by 0.25 /s only
    left = Approaching(side=+1, focal=693.0)
    assert not any(run(left, [(100.0 + 8.0 * i, 120.0 * math.exp(0.25 * 0.05 * i)) for i in range(40)]))
    # a car that comes straight at the camera and stops next to the ego: it grows, its bearing stays
    left = Approaching(side=+1, focal=693.0)
    assert not any(run(left, [(400.0 + 0.5 * i, 60.0 * 1.05 ** i) for i in range(30)]))
    # a parked car the ego rolls past grows and drifts to the rear (image right in the right camera): no alarm
    right = Approaching(side=-1, focal=693.0)
    assert not any(run(right, [(300.0 + 6.0 * i, 80.0 * 1.04 ** i) for i in range(25)]))
    # the ego turns left by 0.02 rad a frame: the image content shifts 13.9 px to the right in both cameras;
    # in the left camera that is the direction of a crossing car, and the rotation is taken out
    left = Approaching(side=+1, focal=693.0)
    assert not any(left.update([(100.0 + 693.0 * 0.02 * i, 80.0 * 1.05 ** i)], -0.02) for i in range(1, 25))
    # dev205: boxes of a standing car that merge and split (the width jumps, the height stays) are no alarm; a truck half hidden,
    # its width cut and uncut from frame to frame while its height grows by 5 % a frame, is
    right = Approaching(side=-1, focal=693.0)
    assert not any(run(right, [(400.0, 60.0 * (1.5 if i % 4 > 1 else 1.0) * 1.02 ** i, 40.0) for i in range(40)]))
    right = Approaching(side=-1, focal=693.0)
    assert any(run(right, [(289.0 - 7.0 * i, 98.0 * (0.7 if i % 3 == 2 else 1.0) * 1.05 ** i, 74.0 * 1.05 ** i) for i in range(1, 12)]))
    # dev206: a small box that grows as fast (a far parked car whose box merges with its neighbour's) is none
    right = Approaching(side=-1, focal=693.0)
    assert not any(run(right, [(60.0, 70.0 * 1.04 ** i, 34.0 * 1.04 ** i) for i in range(1, 9)]))
    # dev208: a high box that comes out from behind a sign (the width jumps, the height does not grow) is an alarm; a low one is none
    hidden = lambda h: [(400.0, 60.0 if i < 3 else 88.0 + 4.0 * i, h) for i in range(9)]
    right = Approaching(side=-1, focal=693.0)
    assert any(run(right, hidden(95.0)))
    right = Approaching(side=-1, focal=693.0)
    assert not any(run(right, hidden(55.0)))
    # two vehicles: one stands, one crosses from the left
    left = Approaching(side=+1, focal=693.0)
    assert [left.update([(100.0 + 7.0 * i, 60.0 * 1.05 ** i), (600.0, 120.0)], 0.0) for i in range(12)] == [False] * 10 + [True, True]
    # a box that vanishes for more than two frames starts a new history
    left = Approaching(side=+1, focal=693.0)
    run(left, [(100.0 + 7.0 * i, 60.0 * 1.05 ** i) for i in range(9)])
    for _ in range(3):
        left.update([], 0.0)
    assert not any(run(left, [(163.0 + 7.0 * i, 60.0 * 1.05 ** (9 + i)) for i in range(5)]))
    # distance on the path: front camera of the agent (1024 x 512, fov 110, 1.5 m behind the centre, 2 m up)
    f, cam = focal_px(1024, 110.0), dict(focal=focal_px(1024, 110.0), size=(1024, 512), cam_x=-1.5, cam_z=2.0)
    straight = np.stack([np.arange(1.0, 21.0), np.zeros(20)], axis=1)

    def box(depth, left, right):  # a vehicle whose near edge is `depth` m from the camera, from `left` to `right` m
        return (512 + f * left / depth, 200.0, 512 + f * right / depth, 256 + f * 2.0 / depth)
    assert abs(gap_ahead([box(12.0, -0.9, 0.9)], straight, **cam) - (12.0 - 1.5 - 2.45)) < 1e-6  # the lead car
    assert gap_ahead([box(12.0, -4.4, -2.6)], straight, **cam) == math.inf                        # next lane
    assert gap_ahead([box(12.0, 2.3, 4.1)], straight, **cam) == math.inf                          # parked at the kerb
    assert gap_ahead([(250.0, 300.0, 780.0, 512.0)], straight, **cam) == math.inf                 # the bonnet
    assert gap_ahead([box(6.0, -0.9, 0.9)], straight, **cam) == math.inf                          # ends behind the bonnet line
    assert safe_speed(gap_ahead([box(7.1, -0.9, 0.9)], straight, **cam)) > 2.0                     # the nearest that is ranged
    bend = np.stack([np.arange(1.0, 21.0), -0.02 * np.arange(1.0, 21.0) ** 2], axis=1)            # a bypass to the left
    assert gap_ahead([box(12.0, -0.9, 0.9)], bend, **cam) == math.inf and gap_ahead([box(12.0, -3.8, -2.0)], bend, **cam) < 9.0
    assert gap_ahead([box(30.0, -0.9, 0.9)], straight, **cam) == math.inf                         # beyond the path
    # stopping distance: the speed allowed at a gap needs exactly that gap; standing at the margin
    v = safe_speed(15.0)
    assert abs(v * 0.3 + v * v / 10.0 + 2.0 - 15.0) < 1e-9 and safe_speed(2.0) == 0.0 and safe_speed(1.0) == 0.0
    # oncoming: a car 26 m ahead of the camera that closes at 9 m/s is an alarm; one that stands ahead of an ego
    # rolling at 3.5 m/s is not, nor one that drives away
    def front(depth):
        return [box(depth, -0.9, 0.9)]
    ahead = Oncoming(f, (1024, 512), 2.0)
    assert [ahead.update(front(26.0 - 9.0 * 0.05 * i), 0.5) for i in range(12)] == [False] * 10 + [True, True]
    ahead = Oncoming(f, (1024, 512), 2.0)
    assert not any(ahead.update(front(20.0 - 3.5 * 0.05 * i), 3.5) for i in range(40))
    ahead = Oncoming(f, (1024, 512), 2.0)
    assert not any(ahead.update(front(12.0 + 8.0 * 0.05 * i), 0.0) for i in range(30))
    # dev39: a parked car whose box flickers by 12 % is an "arrival" in the first MASK_TICKS frames of a stand and none after; a car that
    # comes at the ego past it is still read, and a rolling ego masks nothing
    flick = lambda i: [box(20.0, -4.5, -2.7 - (0.25 if i % 11 < 7 else 0.0))]
    ahead = Oncoming(f, (1024, 512), 2.0)
    reads = [ahead.update(flick(i), 0.0) for i in range(300)]
    assert any(reads[:Oncoming.MASK_TICKS]) and not any(reads[Oncoming.MASK_TICKS + 1:])
    assert any([ahead.update(flick(i) + front(26.0 - 9.0 * 0.05 * i), 0.0) for i in range(12)])
    ahead = Oncoming(f, (1024, 512), 2.0)
    assert any([ahead.update(flick(i), 1.0) for i in range(300)][Oncoming.MASK_TICKS + 1:])
    # dev47: in the right camera a box that grows 40 % in 0.3 s is an arrival though it drifts to the rear; in the left one it is not,
    # and a box that grows 5 % is none
    right, left = Approaching(-1, 693.0), Approaching(+1, 693.0)
    grow = [[(370.0 + 14.0 * i, 70.0 * 1.06 ** i)] for i in range(8)]
    assert any([right.update(b, 0.0) for b in grow]) and not any([left.update(b, 0.0) for b in grow])
    right = Approaching(-1, 693.0)
    assert not any([right.update([(370.0 + 14.0 * i, 70.0 * 1.008 ** i)], 0.0) for i in range(12)])
    # traffic light: a yellow housing with one lit lamp; foliage behind a box is no lamp
    lamp = np.zeros((90, 30, 3), np.uint8)
    lamp[:] = (200, 160, 20)
    assert light_colour(lamp, (0, 0, 30, 90)) == ""
    lamp[8:20, 9:21] = (255, 30, 20)
    assert light_colour(lamp, (0, 0, 30, 90)) == "red"
    lamp[8:20, 9:21], lamp[70:82, 9:21] = (200, 160, 20), (40, 255, 90)
    assert light_colour(lamp, (0, 0, 30, 90)) == "green"
    lamp[:] = (40, 255, 90)
    assert light_colour(lamp, (0, 0, 30, 90)) == "" and light_colour(lamp, (0, 0, 30, 30)) == ""
    print("cross_traffic: motion, distance and light tests ok")


def demo_kin():
    """A car that crawls 25 m away is no arrival, one that comes at 10 m/s from 60 m is one from 45 m on, a box cut by the image is here."""
    cam = Oncoming(1406.0, (1024, 320), 2.0)
    box = lambda r, lat=-3.0: (512 + lat * 1406 / r - 40, 100.0, 512 + lat * 1406 / r + 40, 160 + 1406 * 2.0 / r)
    crawl = [cam._kin([box(25.0 - 0.25 * k)]) for k in range(8)]            # 1 m/s
    assert abs(crawl[0] - 2.5) < 0.01 and all(a > 6.0 for a in crawl[2:]), crawl   # new and near: 10 m/s assumed; then range / 3 m/s floor
    cam.kin_hist = []
    fast = [cam._kin([box(60.0 - 2.5 * k)]) for k in range(8)]              # 10 m/s
    assert abs(fast[0] - 20.0) < 0.01 and abs(fast[4] - 5.0) < 0.3 and abs(fast[7] - 4.25) < 0.3, fast
    assert cam._kin([(300.0, 100.0, 500.0, 319.0)]) == 0.0 and cam._kin([]) == 99.0
    assert cam._kin([box(30.0, lat=3.0)]) == 99.0                             # a car to the right of the ego's line is not oncoming
    print("kin arrival: a crawling queue is no arrival, a fast car is, a cut box is here")


def demo_looming():
    """The whole box of a car that comes grows, in the next lane; a car uncovered from the side or cut by the image's edge is no arrival;
    the rear view ranges a car in the lane to the ego's left and reads it closing."""
    f, (w, h), z = focal_px(1024, 110.0), (1024, 512), 2.0

    def box(r, lat=-3.5, cam_z=z, focal=f, size=(w, h)):      # a car r m away, lat m to the side, on a level road
        u = size[0] / 2 + lat * focal / r
        return (u - 0.95 * focal / r, size[1] / 2 + (cam_z - 1.5) * focal / r, u + 0.95 * focal / r, size[1] / 2 + cam_z * focal / r)
    cam = Looming(f, (w, h), z)
    read = [cam.update([box(40.0 - 0.5 * k)], 0.0) for k in range(30)]            # 10 m/s from 40 m: 25.5 m away at the end
    assert read[-1] and not any(read[:12]) and abs(cam.arrival - 2.55) < 0.5 and cam.arrival_near == cam.arrival, (read, cam.arrival)
    cam, grown = Looming(f, (w, h), z), []
    for k in range(30):       # a car that drives away while the car beside it uncovers it: 20 % wider in 0.5 s, lower, its bottom rising
        x1, y1, x2, y2 = box(20.0 + 0.3 * k)
        grown.append(cam.update([(x1 - 0.2 * min(k / 10.0, 1.0) * (x2 - x1), y1, x2, y2)], 0.0))
    assert not any(grown) and cam.arrival == math.inf
    cam = Looming(f, (w, h), z)
    assert not any(cam.update([(0.0,) + box(12.0 - 0.3 * k, lat=-9.0)[1:]], 0.0) for k in range(20))       # cut by the image's side
    fr = focal_px(800, 90.0)
    rear = Looming(fr, (800, 320), 1.8)
    rear.LANE, rear.REAR, rear.MIN_WIDTH = (1.2, 6.5), True, 14.0
    for k in range(40):       # 8 m/s from 30 m behind, in the lane to the ego's left (the right of the rear image)
        rear.update([box(30.0 - 0.4 * k, lat=3.5, cam_z=1.8, focal=fr, size=(800, 320))], 0.0)
        assert rear.arrival == math.inf or 30.0 - 0.4 * k < 30.0 / rear.REAR_CLOSED + 0.5, (k, rear.arrival)      # dev203: not before half its first range
    assert abs(rear.nearest - 14.4) < 0.5 and abs(rear.arrival - 14.4 / 8.0) < 0.5, (rear.nearest, rear.arrival)
    x1, y1, x2, y2 = box(20.0, lat=4.5, cam_z=1.8, focal=fr, size=(800, 320))
    rear.tracks = []
    for k in range(21):       # dev203: a parked car 20 m back that a passing car uncovers: its box grows to twice the size, it comes no nearer
        part = 0.5 + 0.025 * k
        rear.update([(x1, y1, x1 + (x2 - x1) * part, y1 + (y2 - y1) * part)], 0.0)
        assert rear.arrival == math.inf, (k, rear.arrival)
    rear.update([box(15.0, lat=-3.5, cam_z=1.8, focal=fr, size=(800, 320))], 0.0)
    assert rear.nearest == math.inf                                                # the other side: not that lane
    print("looming: a coming car is read from its whole box, an uncovered or cut one is not; the rear view ranges the next lane")


if __name__ == "__main__":
    demo_kin()
    demo_looming()
    demo()
