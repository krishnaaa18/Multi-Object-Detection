import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

def track_video(
    video_path: str,
    out_path: str,
    model_name: str = "yolov8n.pt",  # or "yolov8n.pt"
    tracker_cfg: str = "configs/tracker_bytetrack.yaml",
    frame_step: int = 1,
    show: bool = False,
):
    model = YOLO(model_name)

    cap = cv2.VideoCapture(video_path)
    assert cap.isOpened(), f"Cannot open video {video_path}"

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    Path(Path(out_path).parent).mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    track_history = defaultdict(lambda: [])

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_step > 1 and frame_idx % frame_step != 0:
            frame_idx += 1
            continue

        # Run tracking on this frame, persist tracks
        results = model.track(
            source=frame,
            tracker=tracker_cfg,
            persist=True,
            classes=[0],           # only 'person' class
            verbose=False,
        )

        result = results[0]
        annotated = result.plot()  # draws boxes + IDs if available

        # Optional: custom trajectory tails
        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xywh.cpu().numpy()
            track_ids = result.boxes.id.int().cpu().tolist()

            for box, tid in zip(boxes, track_ids):
                x, y, w_box, h_box = box
                center = (float(x), float(y))
                track = track_history[tid]
                track.append(center)
                if len(track) > 30:
                    track.pop(0)
                pts = np.array(track, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(
                    annotated, [pts], isClosed=False,
                    color=(0, 255, 255), thickness=2
                )

        writer.write(annotated)
        if show:
            cv2.imshow("Tracking", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", default="outputs/original_video.mp4")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--frame_step", type=int, default=1)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    track_video(
        video_path=args.video,
        out_path=args.out,
        model_name=args.model,
        tracker_cfg=args.tracker,
        frame_step=args.frame_step,
        show=args.show,
    )