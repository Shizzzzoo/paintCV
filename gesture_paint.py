"""
Gesture Paint - draw on the webcam feed using hand gestures.

Gestures:
  Draw            thumb + index pinch, drag
  Erase           thumb + middle pinch, drag
  Select color    hover index fingertip over a palette swatch (~0.8s dwell)
  Fill            hover the FILL button (~0.8s dwell), then thumb+index pinch
                  once inside a closed shape - floods that region with the
                  current color, then auto-reverts to brush mode
  Clear canvas    open palm, held still (~1.5s)

Uses MediaPipe's 21-point hand landmark model (wrist + 4 joints x 5 fingers).
Gesture *classification* (pinch/open-palm) always uses raw landmark positions
so it reacts instantly; the *cursor* used for drawing/hit-testing is smoothed
separately so strokes don't look jittery.
"""
import math
import time

import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector

CAM_WIDTH, CAM_HEIGHT = 1280, 720
PALETTE_HEIGHT = 90

# Pinch distance is expressed as a fraction of the hand's own size (wrist ->
# middle-finger-MCP) rather than a fixed pixel count, so it stays accurate as
# your hand moves closer to / further from the camera. Clamped to sane pixel
# bounds so it doesn't misbehave if the hand-size estimate is briefly noisy.
PINCH_RATIO = 0.4
PINCH_MIN_PX = 15
PINCH_MAX_PX = 90
# Hysteresis: once pinched, fingers must move apart further than the entry
# threshold before a pinch is considered released. Stops rapid draw/erase
# flicker when the raw distance sits right on the boundary.
PINCH_RELEASE_RATIO = 1.35

BRUSH_THICKNESS = 10
ERASER_THICKNESS = 55
CURSOR_SMOOTHING = 0.45  # 0..1, lower = smoother/laggier, higher = snappier/jittery

DWELL_TIME = 0.8
CLEAR_HOLD_TIME = 1.5
CLEAR_MOVE_TOLERANCE = 40
FILL_TOLERANCE = 15  # color-similarity tolerance (0-255) for the flood fill

HAND_LOST_GRACE_FRAMES = 5  # tolerate this many dropped-detection frames before resetting strokes

FINGER_TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}

COLORS = [
    ("Red", (0, 0, 255)),
    ("Orange", (0, 140, 255)),
    ("Yellow", (0, 255, 255)),
    ("Green", (0, 255, 0)),
    ("Blue", (255, 0, 0)),
    ("Purple", (255, 0, 160)),
]

FILL_TOOL_LABEL = "FILL"


def dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


class PointSmoother:
    """Exponential moving average over (x, y) points."""

    def __init__(self, alpha=CURSOR_SMOOTHING):
        self.alpha = alpha
        self.value = None

    def update(self, point):
        if self.value is None:
            self.value = (float(point[0]), float(point[1]))
        else:
            self.value = (
                self.alpha * point[0] + (1 - self.alpha) * self.value[0],
                self.alpha * point[1] + (1 - self.alpha) * self.value[1],
            )
        return (int(self.value[0]), int(self.value[1]))

    def reset(self):
        self.value = None


class HoldTrigger:
    """Tracks how long a boolean condition has been continuously true, with
    tolerance for small drift in an anchor point (e.g. hand center) so a
    naturally shaky hand doesn't keep resetting the timer."""

    def __init__(self, hold_time, drift_tolerance):
        self.hold_time = hold_time
        self.drift_tolerance = drift_tolerance
        self.start_time = None
        self.anchor = None

    def update(self, active, anchor, now):
        if not active:
            self.reset()
            return 0.0
        if self.anchor is None or dist(anchor, self.anchor) > self.drift_tolerance:
            self.start_time = now
            self.anchor = anchor
        return min((now - self.start_time) / self.hold_time, 1.0)

    def reset(self):
        self.start_time = None
        self.anchor = None


def palette_items():
    items = [{"type": "color", "value": color, "label": name} for name, color in COLORS]
    items.append({"type": "tool", "value": "fill", "label": FILL_TOOL_LABEL})
    return items


def swatch_rects(width, items):
    n = len(items)
    w = width // n
    rects = []
    for i, item in enumerate(items):
        x1, x2 = i * w, (i + 1) * w
        rects.append((x1, 0, x2, PALETTE_HEIGHT, item))
    return rects


def point_in_rect(pt, rect):
    x, y = pt
    x1, y1, x2, y2 = rect[:4]
    return x1 <= x <= x2 and y1 <= y <= y2


def draw_palette(frame, rects, active_color, fill_pending, dwell_name, dwell_progress):
    for x1, y1, x2, y2, item in rects:
        if item["type"] == "color":
            cv2.rectangle(frame, (x1, y1), (x2, y2), item["value"], cv2.FILLED)
            if not fill_pending and item["value"] == active_color:
                cv2.rectangle(frame, (x1 + 4, y1 + 4), (x2 - 4, y2 - 4), (255, 255, 255), 3)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 60, 60), cv2.FILLED)
            text_size = cv2.getTextSize(item["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            tx = x1 + ((x2 - x1) - text_size[0]) // 2
            ty = y1 + ((y2 - y1) + text_size[1]) // 2
            cv2.putText(frame, item["label"], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            if fill_pending:
                cv2.rectangle(frame, (x1 + 4, y1 + 4), (x2 - 4, y2 - 4), (255, 220, 0), 3)
        if item["label"] == dwell_name:
            fill_w = int((x2 - x1) * dwell_progress)
            cv2.rectangle(frame, (x1, y2 - 8), (x1 + fill_w, y2), (255, 255, 255), cv2.FILLED)


def merge_canvas(frame, canvas):
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask_inv = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)
    mask_inv = cv2.cvtColor(mask_inv, cv2.COLOR_GRAY2BGR)
    frame_bg = cv2.bitwise_and(frame, mask_inv)
    return cv2.bitwise_or(frame_bg, canvas)


def flood_fill(canvas, seed, color, tolerance=FILL_TOLERANCE):
    h, w = canvas.shape[:2]
    x, y = seed
    if not (0 <= x < w and 0 <= y < h):
        return
    mask = np.zeros((h + 2, w + 2), np.uint8)
    diff = (tolerance, tolerance, tolerance)
    cv2.floodFill(canvas, mask, (x, y), color, diff, diff)


def is_open_palm(fingers):
    return fingers == [1, 1, 1, 1, 1]


def draw_finger_indicators(frame, hand, fingers):
    """Five small dots, one per fingertip, green when that finger is up."""
    lm = hand["lmList"]
    for i, name in enumerate(("thumb", "index", "middle", "ring", "pinky")):
        x, y = lm[FINGER_TIPS[name]][:2]
        color = (0, 255, 0) if fingers[i] else (90, 90, 90)
        cv2.circle(frame, (x, y), 8, color, cv2.FILLED)
        cv2.circle(frame, (x, y), 8, (0, 0, 0), 1)


def draw_legend(frame):
    lines = [
        "pinch thumb+index: draw   pinch thumb+middle: erase",
        "hover a color to select   hover FILL then pinch a shape to fill it",
        "open palm (hold): clear   q: quit",
    ]
    h = frame.shape[0]
    for i, line in enumerate(lines):
        y = h - 60 + i * 20
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    detector = HandDetector(detectionCon=0.7, minTrackCon=0.7, maxHands=1)
    canvas = None
    items = palette_items()

    draw_color = COLORS[0][1]
    prev_draw_pt = None
    prev_erase_pt = None

    draw_smoother = PointSmoother()
    erase_smoother = PointSmoother()

    dwell_name = None
    dwell_start = 0.0

    fill_pending = False  # True once "FILL" is selected, waiting for the next pinch
    await_release = False  # True right after a fill fires, until the pinch is released

    clear_trigger = HoldTrigger(CLEAR_HOLD_TIME, CLEAR_MOVE_TOLERANCE)

    frames_since_seen = 0
    was_drawing = False
    was_erasing = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        if canvas is None:
            canvas = np.zeros((h, w, 3), np.uint8)

        rects = swatch_rects(w, items)
        # flipType=False: we already mirrored the frame above, so let mediapipe's
        # own handedness detection stand rather than having cvzone flip it again.
        hands, frame = detector.findHands(frame, draw=False, flipType=False)

        dwell_progress = 0.0
        now = time.time()

        def reset_strokes():
            nonlocal prev_draw_pt, prev_erase_pt, dwell_name, was_drawing, was_erasing, await_release
            prev_draw_pt = prev_erase_pt = None
            dwell_name = None
            was_drawing = was_erasing = False
            await_release = False
            draw_smoother.reset()
            erase_smoother.reset()
            clear_trigger.reset()

        if hands:
            frames_since_seen = 0
            hand = hands[0]
            lm = hand["lmList"]
            fingers = detector.fingersUp(hand)
            hand_center = hand["center"]
            hand_scale = max(dist(lm[0][:2], lm[9][:2]), 1.0)  # wrist -> middle MCP

            raw_thumb = tuple(lm[4][:2])
            raw_index = tuple(lm[8][:2])
            raw_middle = tuple(lm[12][:2])

            pinch_close = min(max(hand_scale * PINCH_RATIO, PINCH_MIN_PX), PINCH_MAX_PX)
            pinch_open = pinch_close * PINCH_RELEASE_RATIO

            d_thumb_index = dist(raw_thumb, raw_index)
            d_thumb_middle = dist(raw_thumb, raw_middle)

            drawing = d_thumb_index < (pinch_open if was_drawing else pinch_close)

            # A closed fist with only the index finger up rests the thumb
            # right next to the curled middle fingertip - that's not a
            # deliberate erase pinch, so require the index to be down too
            # (a real thumb-middle pinch naturally curls the index in with it).
            erase_candidate = (not drawing) and fingers[1] == 0
            erasing = erase_candidate and d_thumb_middle < (pinch_open if was_erasing else pinch_close)

            if not drawing:
                await_release = False

            was_drawing, was_erasing = drawing, erasing

            draw_finger_indicators(frame, hand, fingers)

            clear_progress = clear_trigger.update(is_open_palm(fingers), hand_center, now)

            if clear_progress > 0:
                cx, cy = hand_center
                cv2.circle(frame, (cx, cy), 40, (255, 255, 255), 4)
                cv2.ellipse(frame, (cx, cy), (40, 40), -90, 0, int(360 * clear_progress), (0, 255, 0), 6)
                if clear_progress >= 1.0:
                    canvas[:] = 0
                    clear_trigger.reset()
                prev_draw_pt = prev_erase_pt = None
                dwell_name = None

            elif drawing:
                pt = draw_smoother.update(raw_index)
                erase_smoother.reset()

                if fill_pending and not await_release:
                    flood_fill(canvas, pt, draw_color)
                    fill_pending = False
                    await_release = True
                    prev_draw_pt = None
                elif await_release:
                    prev_draw_pt = None
                else:
                    cv2.circle(frame, pt, BRUSH_THICKNESS // 2 + 2, draw_color, cv2.FILLED)
                    if prev_draw_pt is not None:
                        cv2.line(canvas, prev_draw_pt, pt, draw_color, BRUSH_THICKNESS, cv2.LINE_AA)
                    prev_draw_pt = pt

                prev_erase_pt = None
                dwell_name = None

            elif erasing:
                raw_mid = ((raw_thumb[0] + raw_middle[0]) // 2, (raw_thumb[1] + raw_middle[1]) // 2)
                pt = erase_smoother.update(raw_mid)
                draw_smoother.reset()
                cv2.circle(frame, pt, ERASER_THICKNESS // 2, (200, 200, 200), 2)
                if prev_erase_pt is not None:
                    cv2.line(canvas, prev_erase_pt, pt, (0, 0, 0), ERASER_THICKNESS, cv2.LINE_AA)
                prev_erase_pt = pt
                prev_draw_pt = None
                dwell_name = None

            else:
                prev_draw_pt = prev_erase_pt = None
                draw_smoother.reset()
                erase_smoother.reset()
                hit = next((r for r in rects if point_in_rect(raw_index, r)), None)
                hit_item = hit[4] if hit else None
                hit_name = hit_item["label"] if hit_item else None
                if hit_item is not None:
                    if dwell_name == hit_name:
                        dwell_progress = min((now - dwell_start) / DWELL_TIME, 1.0)
                        if dwell_progress >= 1.0:
                            if hit_item["type"] == "color":
                                draw_color = hit_item["value"]
                                fill_pending = False
                            else:
                                fill_pending = True
                            dwell_name = None
                    else:
                        dwell_name = hit_name
                        dwell_start = now
                else:
                    dwell_name = None
                cv2.circle(frame, raw_index, 10, (255, 255, 255), cv2.FILLED)
        else:
            frames_since_seen += 1
            if frames_since_seen > HAND_LOST_GRACE_FRAMES:
                reset_strokes()

        frame = merge_canvas(frame, canvas)
        draw_palette(frame, rects, draw_color, fill_pending, dwell_name, dwell_progress)
        draw_legend(frame)

        cv2.imshow("Gesture Paint", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
