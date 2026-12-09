"""Object detection with a pre-trained YOLO model (Ultralytics)."""
import numpy as np


def _to_numpy(value):
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=float)


def detections_from_result(result, allowed_classes=None):
    """YOLO result -> array of rows [x1, y1, x2, y2, score, class]."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 6))
    xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
    conf = _to_numpy(boxes.conf).reshape(-1, 1)
    cls = _to_numpy(boxes.cls).reshape(-1, 1)
    dets = np.hstack([xyxy, conf, cls])
    if allowed_classes is not None:
        dets = dets[np.isin(dets[:, 5], list(allowed_classes))]
    return dets


def class_ids_from_names(names, wanted):
    """Turn ['person', 'car'] into {0, 2} using the model's {id: name} dictionary."""
    lookup = {str(name).lower(): int(idx) for idx, name in dict(names).items()}
    missing = [w for w in wanted if w.lower() not in lookup]
    if missing:
        raise ValueError(f"Unknown class name(s): {', '.join(missing)}")
    return {lookup[w.lower()] for w in wanted}


class Detector:
    def __init__(self, model_path="yolov8n.pt", conf=0.35, imgsz=640, allowed_classes=None):
        from ultralytics import YOLO  # imported here so the other modules work without it
        self.model = YOLO(model_path)
        self.names = dict(self.model.names)
        self.conf = conf
        self.imgsz = imgsz
        self.allowed_classes = allowed_classes

    def detect(self, frame):
        results = self.model(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)
        return detections_from_result(results[0], self.allowed_classes)
