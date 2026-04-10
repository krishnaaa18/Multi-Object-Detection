# Multi-Object Player Tracking in Football Video

This project detects and tracks football players in a public YouTube match video using YOLO11 and ByteTrack, assigning stable IDs over the full video and generating an annotated output video.[web:3][web:50]

## Video Source

- Public video: `<TITLE>`
- URL: `YOUTUBE_VIDEO_URL`

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Usage

1. Download the video:

```bash
python src/download_video.py --url "<YOUTUBE_URL>"
```

2. Run detection + tracking:

```bash
python src/detect_track.py --video outputs/original_video.mp4 --out outputs/annotated_video.mp4
```

3. Save example frames:

```bash
python src/save_screens.py
```

Outputs:
- `outputs/annotated_video.mp4` – bounding boxes + unique IDs
- `outputs/screenshots/frame_*.jpg` – sample result images

## Assumptions & Limitations

- Generic `person` class only; no explicit team labels.
- Long occlusions and extreme camera motion may still cause ID switches.