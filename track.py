"""Real-time object detection and tracking (YOLO + SORT).

Examples (Windows PowerShell):
    py track.py                          webcam
    py track.py --source my_video.mp4    video file
    py track.py --source my_video.mp4 --save output.mp4 --classes person car
Press Q or Esc in the video window to stop.
"""
import argparse
import sys
import time

import cv2

from detector import Detector, class_ids_from_names
from tracker import Sort
from visualize import TrailDrawer, draw_status, draw_tracks

WINDOW = "Object Detection and Tracking (press Q to quit)"


def build_parser():
    p = argparse.ArgumentParser(description="YOLO object detection with SORT tracking.")
    p.add_argument("--source", default="0", help="webcam number (0, 1...) or path to a video file")
    p.add_argument("--model", default="yolov8n.pt", help="YOLO weights file (downloaded automatically)")
    p.add_argument("--conf", type=float, default=0.35, help="minimum detection confidence (0-1)")
    p.add_argument("--imgsz", type=int, default=640, help="detection size; smaller is faster (e.g. 480)")
    p.add_argument("--classes", nargs="+", help="only track these classes, e.g. person car")
    p.add_argument("--save", help="save the result to this video file, e.g. output.mp4")
    p.add_argument("--no-display", action="store_true", help="do not open a window")
    p.add_argument("--no-trails", action="store_true", help="do not draw movement trails")
    p.add_argument("--max-age", type=int, default=30, help="frames to remember a lost object")
    p.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = no limit)")
    return p


def open_source(source):
    if source.isdigit():
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)  # CAP_DSHOW starts faster on Windows
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open the video source '{source}'. "
                         "Check the webcam is free, or the file path is correct.")
    return cap


def main(argv=None):
    args = build_parser().parse_args(argv)

    print("Loading the model (the first run downloads about 6 MB)...")
    detector = Detector(args.model, args.conf, args.imgsz)
    if args.classes:
        detector.allowed_classes = class_ids_from_names(detector.names, args.classes)
    tracker = Sort(max_age=args.max_age)
    trails = None if args.no_trails else TrailDrawer()

    cap = open_source(args.source)
    writer = None
    seen_ids, frames, fps = set(), 0, 0.0
    started = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break  # end of the video (or the webcam stopped)
            t0 = time.time()
            tracks = tracker.update(detector.detect(frame))
            seen_ids.update(int(t[4]) for t in tracks)
            if trails:
                trails.update(tracks)
                trails.draw(frame)
            draw_tracks(frame, tracks, detector.names)
            fps = 0.9 * fps + 0.1 / max(time.time() - t0, 1e-6) if frames else 1 / max(time.time() - t0, 1e-6)
            draw_status(frame, fps, len(tracks))

            if args.save:
                if writer is None:
                    h, w = frame.shape[:2]
                    rate = cap.get(cv2.CAP_PROP_FPS) or 25
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), rate, (w, h))
                writer.write(frame)
            if not args.no_display:
                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
            frames += 1
            if args.max_frames and frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    elapsed = max(time.time() - started, 1e-6)
    print(f"Done. {frames} frames, {frames / elapsed:.1f} FPS on average, "
          f"{len(seen_ids)} different objects tracked.")
    if args.save:
        print(f"Saved to {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
