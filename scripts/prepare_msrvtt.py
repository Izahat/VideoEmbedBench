#!/usr/bin/env python3
"""Download 20 duration-filtered MSR-VTT test clips and captions from Hugging Face."""
import argparse
import json
import random
import shutil
import subprocess
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "VLM2Vec/MSR-VTT"
EXCLUDED_VIDEO_IDS = {"video7592"}


def probe_duration(path: Path) -> float:
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ], text=True).strip()
    return float(raw)


def prepare(output: Path, count: int = 19, minimum: float = 15, maximum: float = 30) -> Path:
    metadata_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename="msrvtt_test_1k.json")
    rows = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    video_dir = output / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    selected = []
    for row in rows:
        if row["video_id"] in EXCLUDED_VIDEO_IDS:
            continue
        segment_duration = float(row["end time"]) - float(row["start time"])
        if not minimum <= segment_duration <= maximum:
            continue
        target = video_dir / f"video_{len(selected) + 1:03}.mp4"
        try:
            cached = hf_hub_download(
                repo_id=REPO_ID, repo_type="dataset",
                filename=f"raw_videos/{row['video']}",
            )
            # Hub cache blobs are intentionally read-only. copy2 preserves that
            # mode, which prevents rerunning this script from replacing a clip.
            target.unlink(missing_ok=True)
            shutil.copyfile(cached, target)
            target.chmod(0o644)
            actual_duration = probe_duration(target)
            if not minimum <= actual_duration <= maximum:
                target.unlink(missing_ok=True)
                continue
        except PermissionError as exc:
            target.unlink(missing_ok=True)
            raise PermissionError(
                f"Cannot write {target}; check owner/write permission on {video_dir}"
            ) from exc
        except Exception as exc:
            target.unlink(missing_ok=True)
            print(f"Skipping {row['video_id']}: {exc}")
            continue
        selected.append((row, target, actual_duration))
        print(f"[{len(selected)}/{count}] {row['video_id']} · {actual_duration:.1f}s")
        if len(selected) == count:
            break

    if len(selected) < count:
        raise RuntimeError(f"Downloaded only {len(selected)} usable clips; requested {count}")

    rng = random.Random(2026)
    captions = [row["caption"] for row, _, _ in selected]
    samples = []
    for index, (row, video_path, duration) in enumerate(selected):
        negatives = [caption for j, caption in enumerate(captions) if j != index]
        rng.shuffle(negatives)
        samples.append({
            "id": f"video_{index + 1:03}",
            "video": f"videos/{video_path.name}",
            "duration_seconds": round(duration, 3),
            "captions": {
                "positive": [row["caption"]],
                "negative": negatives[:5],
            },
            "source": {
                "dataset": "MSR-VTT",
                "repository": f"https://huggingface.co/datasets/{REPO_ID}",
                "video_id": row["video_id"],
                "url": row["url"],
                "category": row["category"],
                "segment_start": row["start time"],
                "segment_end": row["end time"],
            },
        })
    annotations = output / "annotations.json"
    annotations.write_text(json.dumps({
        "dataset": "MSR-VTT test_1k subset",
        "source": f"https://huggingface.co/datasets/{REPO_ID}",
        "count": len(samples),
        "duration_filter_seconds": [minimum, maximum],
        "negative_caption_policy": "Five captions sampled from other selected videos; retrieval metrics use each video's positive caption as its query.",
        "samples": samples,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return annotations


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "dataset")
    parser.add_argument("--count", type=int, default=19)
    parser.add_argument("--min-duration", type=float, default=15)
    parser.add_argument("--max-duration", type=float, default=30)
    args = parser.parse_args()
    print(f"Wrote {prepare(args.output, args.count, args.min_duration, args.max_duration)}")
