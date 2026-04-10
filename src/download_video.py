import argparse
import yt_dlp
from pathlib import Path

def download_video(url: str, out_dir: str = "outputs"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "format": "mp4",
        "outtmpl": str(Path(out_dir) / "original_video.%(ext)s"),
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--out_dir", default="output")
    args = parser.parse_args()
    download_video(args.url, args.out_dir)