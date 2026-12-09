"""SORT (Simple Online and Realtime Tracking) written with NumPy and SciPy.

Reference: Bewley et al., "Simple Online and Realtime Tracking", 2016.

How it works, every frame:
1. Each tracked object has a Kalman filter that PREDICTS where its box will be now.
2. New detections are MATCHED to those predictions with the Hungarian algorithm,
   using IoU (overlap) as the score.
3. Matched tracks are updated, unmatched detections start new tracks, and tracks that
   have not been seen for `max_age` frames are deleted.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(boxes_a, boxes_b):
    """IoU of every box in A (N,4) with every box in B (M,4). Boxes are x1, y1, x2, y2."""
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def bbox_to_z(bbox):
    """[x1, y1, x2, y2] -> [center x, center y, area, aspect ratio]."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    return np.array([bbox[0] + w / 2.0, bbox[1] + h / 2.0, w * h, w / max(h, 1e-6)])


def z_to_bbox(x):
    """Kalman state -> [x1, y1, x2, y2] (NaNs if the state is not a valid box)."""
    cx, cy, s, r = x[0], x[1], x[2], x[3]
    if s <= 0 or r <= 0:
        return np.full(4, np.nan)
    w = np.sqrt(s * r)
    h = s / w
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0])


class KalmanBoxTracker:
    """One tracked object. State: [cx, cy, area, ratio, vx, vy, v_area]."""

    def __init__(self, bbox, track_id, cls=-1, score=1.0):
        self.id = track_id
        self.cls = cls
        self.score = score
        self.x = np.zeros((7, 1))
        self.x[:4, 0] = bbox_to_z(bbox)
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0  # constant-velocity motion
        self.H = np.zeros((4, 7))
        self.H[:4, :4] = np.eye(4)
        self.R = np.diag([1.0, 1.0, 10.0, 10.0])
        self.P = np.eye(7)
        self.P[4:, 4:] *= 1000.0  # we know nothing about the speed at first
        self.P *= 10.0
        self.Q = np.eye(7)
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01
        self.age = 0
        self.hits = 1
        self.hit_streak = 1
        self.time_since_update = 0
        self.confirmed = False  # becomes True after min_hits detections in a row

    def predict(self):
        if self.x[6, 0] + self.x[2, 0] <= 0:
            self.x[6, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return z_to_bbox(self.x[:, 0])

    def update(self, bbox, cls=None, score=None):
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        if cls is not None:
            self.cls = cls
        if score is not None:
            self.score = score
        z = bbox_to_z(bbox).reshape(4, 1)
        y = z - self.H @ self.x
        s_mat = self.H @ self.P @ self.H.T + self.R
        k_gain = self.P @ self.H.T @ np.linalg.inv(s_mat)
        self.x = self.x + k_gain @ y
        self.P = (np.eye(7) - k_gain @ self.H) @ self.P

    @property
    def bbox(self):
        return z_to_bbox(self.x[:, 0])


def associate(det_boxes, trk_boxes, det_cls, trk_cls, iou_threshold, class_aware=True):
    """Match detections to tracks. Returns (matches, unmatched_detections, unmatched_tracks)."""
    n_det, n_trk = len(det_boxes), len(trk_boxes)
    if n_det == 0 or n_trk == 0:
        return [], list(range(n_det)), list(range(n_trk))
    iou = iou_matrix(det_boxes, trk_boxes)
    if class_aware:  # a "person" box can never be matched to a "chair" track
        iou = iou * (np.asarray(det_cls)[:, None] == np.asarray(trk_cls)[None, :])
    rows, cols = linear_sum_assignment(-iou)
    matches = []
    unmatched_det = set(range(n_det))
    unmatched_trk = set(range(n_trk))
    for r, c in zip(rows, cols):
        if iou[r, c] >= iou_threshold:
            matches.append((int(r), int(c)))
            unmatched_det.discard(int(r))
            unmatched_trk.discard(int(c))
    return matches, sorted(unmatched_det), sorted(unmatched_trk)


class Sort:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3, class_aware=True):
        self.max_age = max_age            # frames a lost object is remembered
        self.min_hits = min_hits          # detections needed before an ID is shown
        self.iou_threshold = iou_threshold
        self.class_aware = class_aware
        self.trackers = []
        self.frame_count = 0
        self.next_id = 1

    def update(self, detections=None):
        """detections: rows of [x1, y1, x2, y2, score, class]. Call once per frame.

        Returns rows of [x1, y1, x2, y2, track_id, score, class].
        """
        dets = self._prepare(detections)
        self.frame_count += 1

        predicted = []
        for trk in self.trackers:
            predicted.append(trk.predict())
        predicted = np.array(predicted).reshape(-1, 4)
        valid = ~np.isnan(predicted).any(axis=1)
        self.trackers = [t for t, ok in zip(self.trackers, valid) if ok]
        predicted = predicted[valid]

        matches, unmatched_det, _ = associate(
            dets[:, :4], predicted, dets[:, 5],
            np.array([t.cls for t in self.trackers]), self.iou_threshold, self.class_aware,
        )
        for d, t in matches:
            self.trackers[t].update(dets[d, :4], dets[d, 5], dets[d, 4])
        for d in unmatched_det:
            self.trackers.append(KalmanBoxTracker(dets[d, :4], self.next_id, dets[d, 5], dets[d, 4]))
            self.next_id += 1

        results = []
        for trk in self.trackers:
            if trk.hit_streak >= self.min_hits:
                trk.confirmed = True
            shown = trk.confirmed or self.frame_count <= self.min_hits
            if trk.time_since_update < 1 and shown:
                results.append([*trk.bbox, trk.id, trk.score, trk.cls])
        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
        return np.array(results, dtype=float).reshape(-1, 7)

    @staticmethod
    def _prepare(detections):
        if detections is None:
            return np.zeros((0, 6))
        dets = np.asarray(detections, dtype=float)
        if dets.size == 0:
            return np.zeros((0, 6))
        dets = dets.reshape(len(dets), -1)
        if dets.shape[1] < 5:  # no score given
            dets = np.hstack([dets, np.ones((len(dets), 1))])
        if dets.shape[1] < 6:  # no class given
            dets = np.hstack([dets, -np.ones((len(dets), 1))])
        return dets[:, :6]
