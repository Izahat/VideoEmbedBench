#!/usr/bin/env python3
"""Generate the small, reproducible 20-clip synthetic smoke-test dataset."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = [
    ("yellow square moves left to right", "yellow", "square", "left-to-right"),
    ("red square moves right to left", "red", "square", "right-to-left"),
    ("blue square moves up and down", "blue", "square", "vertical"),
    ("green square moves diagonally", "green", "square", "diagonal"),
    ("orange square moves in a loop", "orange", "square", "loop"),
    ("purple square moves left to right", "purple", "square", "left-to-right"),
    ("cyan square moves right to left", "cyan", "square", "right-to-left"),
    ("white square moves up and down", "white", "square", "vertical"),
    ("magenta square moves diagonally", "magenta", "square", "diagonal"),
    ("pink square moves in a loop", "pink", "square", "loop"),
    ("lime square moves left to right", "lime", "square", "left-to-right"),
    ("gold square moves right to left", "gold", "square", "right-to-left"),
    ("navy square moves up and down", "navy", "square", "vertical"),
    ("coral square moves diagonally", "coral", "square", "diagonal"),
    ("teal square moves in a loop", "teal", "square", "loop"),
    ("silver square moves left to right", "silver", "square", "left-to-right"),
    ("maroon square moves right to left", "maroon", "square", "right-to-left"),
    ("olive square moves up and down", "olive", "square", "vertical"),
    ("beige square moves diagonally", "beige", "square", "diagonal"),
    ("black square moves in a loop", "black", "square", "loop"),
]


def generate(out: Path, duration: int = 15) -> Path:
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is required to generate the sample videos")
    video_dir = out / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    rows = []
    for i, (caption, color, shape, motion) in enumerate(SAMPLES, 1):
        x = {
            "left-to-right": "mod(t*18,260)",
            "right-to-left": "260-mod(t*18,260)",
            "vertical": "140",
            "diagonal": "mod(t*18,260)",
            "loop": "140+100*sin(t*0.42)",
        }[motion]
        y = {
            "left-to-right": "75",
            "right-to-left": "75",
            "vertical": "mod(t*12,130)",
            "diagonal": "mod(t*10,130)",
            "loop": "70+50*cos(t*0.42)",
        }[motion]
        size = 34 if shape == "square" else 34
        shape_filter = f"drawbox=x='{x}':y='{y}':w={size}:h={size}:color={color}:t=fill"
        # A small title makes these deterministic fixtures easy to inspect; this is
        # a synthetic smoke-test corpus, not an accuracy benchmark for real footage.
        draw_text = f"drawtext=fontfile={font}:text='Sample {i:02d} - {caption}':fontcolor=white:fontsize=13:x=8:y=8"
        path = video_dir / f"sample_{i:02d}.mp4"
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"color=c=0x202938:s=320x180:r=8:d={duration}",
            "-vf", f"{shape_filter},{draw_text}", "-an", "-c:v", "mpeg4",
            "-q:v", "8", "-pix_fmt", "yuv420p", str(path),
        ], check=True)
        rows.append({
            "id": f"synthetic-{i:02d}", "video_path": f"data/videos/{path.name}",
            "caption": caption, "duration_seconds": duration,
        })
    manifest = out / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--duration", type=int, choices=range(15, 31), default=15)
    args = parser.parse_args()
    print(generate(args.output, args.duration))
