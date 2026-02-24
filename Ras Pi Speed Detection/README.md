# Ras Pi Speed Detection

Live object detection and **real-world speed estimation** for people and vehicles from a video stream (e.g. Raspberry Pi camera).

## What it does

- Reads video from a URL (e.g. `http://10.32.204.61:5000/`) or a local camera.
- Runs **YOLOv8** to detect: person, car, truck, bus, motorcycle.
- **Tracks** each vehicle across frames and estimates speed in km/h or mph.
- Draws bounding boxes and labels (class, confidence, and speed for vehicles) on the feed.
- Press **q** to quit.

## How it works

1. **Detection**: YOLOv8 nano (`yolov8n.pt`) finds people and vehicles in each frame.
2. **Tracking**: Built-in tracker keeps stable IDs across frames so the same vehicle is followed over time.
3. **Speed**: For each vehicle, the script stores recent center positions and timestamps. Speed = (pixel distance ÷ `PIXELS_PER_METER`) ÷ time, then converted to km/h or mph.
4. **Calibration**: `PIXELS_PER_METER` maps pixel movement to real-world distance; set it using a known length in your scene (e.g. lane width) for accurate speed.

## Requirements

- Python 3
- OpenCV (`opencv-python` or `opencv-python-headless` for headless)
- Ultralytics YOLO (`ultralytics`)
- Model file `yolov8n.pt` in the same folder (included)

```bash
pip install opencv-python ultralytics
```

## Run

```bash
python vehicle_speed.py
```

## Settings (top of `vehicle_speed.py`)

| Setting | Description |
|--------|-------------|
| `VIDEO_URL` | Video source: stream URL (e.g. `"http://10.32.204.61:5000/"`) or `0` for default local camera |
| `PIXELS_PER_METER` | Calibration: pixels per meter in your scene. Measure a known length (e.g. lane width) in pixels and set `pixels / meters` |
| `SPEED_UNIT` | `"km/h"` or `"mph"` |
| `MIN_TIME_DELTA` | Minimum time (seconds) between position samples for speed; larger = less noise, slower update |

## Functions and logic

### Data flow diagram

![Data flow diagram](data-flow-diagram.png)

### Libraries and main functions

| Source | Function / object | Purpose |
|--------|--------------------|--------|
| **cv2** | `VideoCapture(url)` | Opens video from URL or camera index (e.g. `0`). |
| **cv2** | `cap.read()` | Returns `(ret, frame)` — next frame and success flag. |
| **cv2** | `rectangle(img, pt1, pt2, color, thickness)` | Draws bounding box on the image. |
| **cv2** | `putText(img, text, org, font, size, color, thickness)` | Draws label text (class, confidence, speed). |
| **cv2** | `imshow(name, frame)` | Shows the frame in a window. |
| **cv2** | `waitKey(ms)` | Waits for key; returns key code (e.g. `q` to quit). |
| **ultralytics** | `YOLO("yolov8n.pt")` | Loads the YOLOv8 nano detection model. |
| **ultralytics** | `model.track(frame, persist=True)` | Runs detection + tracking; returns results with stable `box.id` per object. |
| **collections** | `defaultdict(list)` | `track_history[track_id]` is a list; new keys get `[]` by default. |
| **time** | `time.time()` | Current timestamp in seconds (for speed time delta). |

### Data flow and logic

1. **Video input**  
   `cv2.VideoCapture(VIDEO_URL)` opens the stream. Each loop iteration: `cap.read()` gives one `frame`.

2. **Detection + tracking**  
   `model.track(frame, persist=True)` runs YOLOv8 and assigns a **track ID** to each object so the same vehicle keeps the same ID across frames.  
   Each `result` has `result.boxes`; each `box` has:
   - `box.xyxy[0]` → `(x1, y1, x2, y2)` (bounding box)
   - `box.cls[0]` → class index
   - `box.conf[0]` → confidence
   - `box.id[0]` → track ID (when tracking)

3. **Filtering**  
   Only boxes whose class is in `DETECT_CLASSES` (person, car, truck, bus, motorcycle) are used. Bounding box center is `(x_center, y_center)`.

4. **Speed estimation (vehicles only)**  
   - For each vehicle with a track ID, append `(x_center, y_center, timestamp)` to `track_history[track_id]`.  
   - Keep only the last `MAX_HISTORY` points.  
   - To get speed: take the **last two** points in history, compute:
     - **Time delta** `dt = t_current - t_previous` (seconds).  
     - **Pixel distance** `sqrt((x1-x0)² + (y1-y0)²)`.  
     - **Real distance** `distance_m = pixel_dist / PIXELS_PER_METER` (meters).  
     - **Speed** `speed_mps = distance_m / dt` (m/s), then convert to km/h or mph.  
   - Speed is only shown if `dt >= MIN_TIME_DELTA` to reduce noise.

5. **Drawing**  
   For each kept detection: draw rectangle and a single line of text: `label`, confidence, and (for vehicles) speed.

6. **Cleanup**  
   After each frame, any track ID not seen in the current frame is removed from `track_history` so memory doesn’t grow and old IDs don’t linger.

7. **Display and exit**  
   `cv2.imshow` updates the window; `cv2.waitKey(1)` checks for keypress; if `q` is pressed, the loop breaks and the script releases the capture and closes windows.

## Raspberry Pi

You can run this on a Raspberry Pi. Use `opencv-python-headless` if there is no display. For the Pi’s own camera, set `VIDEO_URL = 0`. YOLOv8n is relatively light; reduce resolution or skip frames if needed for real-time performance.
