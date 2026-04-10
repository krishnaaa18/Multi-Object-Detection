import argparse
from pathlib import Path
import cv2


def save_frames(video_path: str, out_dir: str = "outputs/screenshot", step: int = 120):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_idx = 0
    saved_count = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame_idx % step == 0:
            file_name = out_path / f"frame_{frame_idx:06d}.jpg"
            cv2.imwrite(str(file_name), frame)
            saved_count += 1

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

    print(f"Saved {saved_count} screenshots to: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save screenshots from a video")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--out_dir", default="outputs/screenshots", help="Folder to save screenshots")
    parser.add_argument("--step", type=int, default=120, help="Save every Nth frame")
    args = parser.parse_args()

    save_frames(
        video_path=args.video,
        out_dir=args.out_dir,
        step=args.step
    )