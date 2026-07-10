# Gesture Paint

Draw on your webcam feed using one hand, no mouse or keyboard.

## Setup

```
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

## Run

```
./venv/bin/python gesture_paint.py
```

Press `q` or `Esc` to quit.

## Gestures

| Action | Gesture |
|---|---|
| Draw | Pinch thumb + index finger, drag |
| Erase | Pinch thumb + middle finger, drag |
| Pick a color | Hover index fingertip over a palette swatch for ~0.8s |
| Clear canvas | Open palm, held still for ~1.5s |

## Notes

- Single hand only (`maxHands=1` in `gesture_paint.py`); increase if you want two-hand support.
- All timing/thresholds (pinch distance, dwell time, hold time) are constants at the
  top of `gesture_paint.py` — tune them if gestures feel too twitchy or too slow.
- First run downloads the MediaPipe hand-landmark model automatically (`hand_landmarker.task`).
