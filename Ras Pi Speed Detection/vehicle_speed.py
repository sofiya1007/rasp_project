import cv2
import time
from collections import defaultdict
from ultralytics import YOLO

# ===== USER SETTINGS =====
VIDEO_URL = "http://10.32.204.61:5000/"
# Pixels that represent 1 meter in your scene (calibrate using a known distance, e.g. lane width)
PIXELS_PER_METER = 80.0
# Use "km/h" or "mph"
SPEED_UNIT = "km/h"
# Minimum time (seconds) between samples to estimate speed (reduces noise)
MIN_TIME_DELTA = 0.15
# =========================

# Speed conversion: m/s -> km/h = *3.6, m/s -> mph = *2.237
MPS_TO_KMH = 3.6
MPS_TO_MPH = 2.237

VEHICLE_CLASSES = ["car", "truck", "bus", "motorcycle"]
DETECT_CLASSES = ["person"] + VEHICLE_CLASSES

# Load YOLO model (local file)
model = YOLO("yolov8n.pt")

# Open Raspberry Pi stream
cap = cv2.VideoCapture(VIDEO_URL)

if not cap.isOpened():
    print("Error: Cannot open video stream")
    exit()

# Track history: track_id -> [(x_center, y_center, timestamp), ...]
track_history = defaultdict(list)
MAX_HISTORY = 30  # keep last N points per track

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    now = time.time()

    # Run YOLO with tracking (persist keeps IDs across frames)
    results = model.track(frame, persist=True, verbose=False)
    seen_ids = set()

    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            confidence = float(box.conf[0])

            if label not in DETECT_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x_center = (x1 + x2) // 2
            y_center = (y1 + y2) // 2

            # Get track ID (if tracking)
            track_id = None
            if box.id is not None:
                track_id = int(box.id[0])
                seen_ids.add(track_id)

            speed_text = ""
            if track_id is not None and label in VEHICLE_CLASSES:
                # Append current position and time
                track_history[track_id].append((x_center, y_center, now))
                # Keep only recent history
                track_history[track_id] = track_history[track_id][-MAX_HISTORY:]

                history = track_history[track_id]
                if len(history) >= 2:
                    (x0, y0, t0) = history[-2]
                    (x1_h, y1_h, t1_h) = history[-1]
                    dt = t1_h - t0
                    if dt >= MIN_TIME_DELTA:
                        pixel_dist = ((x1_h - x0) ** 2 + (y1_h - y0) ** 2) ** 0.5
                        distance_m = pixel_dist / PIXELS_PER_METER
                        speed_mps = distance_m / dt
                        if SPEED_UNIT == "mph":
                            speed_val = speed_mps * MPS_TO_MPH
                        else:
                            speed_val = speed_mps * MPS_TO_KMH
                        speed_text = f" {speed_val:.1f} {SPEED_UNIT}"

            # Draw box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label_text = f"{label} {confidence:.2f}{speed_text}"
            cv2.putText(
                frame,
                label_text,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

    # Prune stale track IDs (not seen in current frame)
    for tid in list(track_history.keys()):
        if tid not in seen_ids:
            del track_history[tid]

    cv2.imshow("YOLO Detection - Pi Live Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
