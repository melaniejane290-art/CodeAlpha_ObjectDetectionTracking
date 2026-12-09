# CodeAlpha_ObjectDetectionTracking

Real-time object detection and tracking in Python for the CodeAlpha AI internship (Task 4).

- **Detection:** pre-trained YOLOv8 (Ultralytics) finds objects in every video frame.
- **Tracking:** SORT (Kalman filter + Hungarian matching on IoU), written from scratch with NumPy and SciPy, gives each object an ID that stays the same from frame to frame.
- **Display:** OpenCV window with bounding boxes, labels with tracking IDs, movement trails and an FPS counter.

## Setup (Windows)
```powershell
py -m venv venv
venv\Scripts\activate
pip install --default-timeout=120 --retries 10 -r requirements.txt
```

## Run
```powershell
py track.py                                   # webcam
py track.py --source my_video.mp4             # video file
py track.py --source my_video.mp4 --save output.mp4 --classes person car
```
Press **Q** or **Esc** in the video window to stop. The first run downloads the YOLOv8n weights (about 6 MB).

Useful options: `--conf 0.5` (stricter detections), `--imgsz 480` (faster), `--no-trails`, `--max-age 30`.

## Tests
```powershell
pytest -v
```
The tracker is tested with simulated moving objects (steady IDs, short and long disappearances, new objects, jitter, different classes).

## How SORT works
1. Each tracked object has a Kalman filter that predicts where its box will be in the next frame.
2. New detections are matched to the predicted boxes with the Hungarian algorithm, using IoU (overlap) as the score.
3. Matched tracks are updated, unmatched detections start new tracks, and tracks not seen for `max-age` frames are removed.

## Files
- `track.py` – command-line program (video input, display, saving)
- `detector.py` – YOLO wrapper
- `tracker.py` – SORT tracker
- `visualize.py` – boxes, labels, trails, status bar
- `tests/` – unit tests
