import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO


def ensure_parent(path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def export_tracking_csv(
    video_path: str,
    csv_path: str,
    model_name: str = "yolov8n.pt",
    tracker_cfg: str = "bytetrack.yaml",
    conf: float = 0.25,
    iou: float = 0.45,
    frame_step: int = 1,
):
    model = YOLO(model_name)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    ensure_parent(csv_path)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame_idx",
            "track_id",
            "class_id",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "cx",
            "cy",
            "width",
            "height",
        ])

        frame_idx = 0
        rows_written = 0

        while True:
            success, frame = cap.read()
            if not success:
                break

            if frame_step > 1 and frame_idx % frame_step != 0:
                frame_idx += 1
                continue

            result = model.track(
                frame,
                persist=True,
                tracker=tracker_cfg,
                conf=conf,
                iou=iou,
                classes=[0],   # person only
                verbose=False,
            )[0]

            if result.boxes is not None and result.boxes.is_track and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy().astype(int)
                class_ids = result.boxes.cls.int().cpu().tolist() if result.boxes.cls is not None else [0] * len(boxes)
                confs = result.boxes.conf.cpu().numpy().tolist() if result.boxes.conf is not None else [0.0] * len(boxes)
                track_ids = result.boxes.id.int().cpu().tolist()

                for box, cls_id, score, track_id in zip(boxes, class_ids, confs, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    width = int(x2 - x1)
                    height = int(y2 - y1)

                    writer.writerow([
                        frame_idx,
                        track_id,
                        cls_id,
                        round(float(score), 4),
                        x1,
                        y1,
                        x2,
                        y2,
                        cx,
                        cy,
                        width,
                        height,
                    ])
                    rows_written += 1

            frame_idx += 1

    cap.release()
    print(f"CSV saved to: {csv_path}")
    print(f"Frames processed: {frame_idx}")
    print(f"Rows written: {rows_written}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLOv8n + ByteTrack results to CSV")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--csv", default="outputs/tracks.csv", help="Path to output CSV")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model name/path")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Tracker config")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold")
    parser.add_argument("--frame_step", type=int, default=1, help="Process every Nth frame")
    args = parser.parse_args()

    export_tracking_csv(
        video_path=args.video,
        csv_path=args.csv,
        model_name=args.model,
        tracker_cfg=args.tracker,
        conf=args.conf,
        iou=args.iou,
        frame_step=args.frame_step,
    )