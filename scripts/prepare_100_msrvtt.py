#!/usr/bin/env python3
"""Download 100 duration-filtered MSR-VTT test clips and captions."""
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


def prepare(output: Path = ROOT / "dataset/msrvtt_100", count: int = 100,
            minimum: float = 15, maximum: float = 30) -> Path:
    if count < 2:
        raise ValueError("count must be at least 2 for retrieval evaluation")
    metadata_path = hf_hub_download(
        repo_id=REPO_ID, repo_type="dataset", filename="msrvtt_test_1k.json"
    )
    rows = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    output = output.resolve()
    video_dir = output / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    selected = []

    for row in rows:
        video_id = str(row["video_id"])
        if video_id in EXCLUDED_VIDEO_IDS:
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
            target.unlink(missing_ok=True)
            shutil.copyfile(cached, target)
            target.chmod(0o644)
            duration = probe_duration(target)
            if not minimum <= duration <= maximum:
                target.unlink(missing_ok=True)
                continue
        except PermissionError as exc:
            target.unlink(missing_ok=True)
            raise PermissionError(f"Cannot write {target}; check permissions on {video_dir}") from exc
        except Exception as exc:
            target.unlink(missing_ok=True)
            print(f"Skipping {video_id}: {exc}")
            continue

        selected.append((row, target, duration))
        print(f"Prepared {len(selected)}/{count}: {video_id} ({duration:.1f}s)", flush=True)
        if len(selected) == count:
            break

    if len(selected) < count:
        raise RuntimeError(f"Downloaded {len(selected)} usable clips; requested {count}")

    captions = [row["caption"] for row, _, _ in selected]
    rng = random.Random(2026)
    samples = []
    for index, (row, video_path, duration) in enumerate(selected):
        negatives = [caption for j, caption in enumerate(captions) if j != index]
        rng.shuffle(negatives)
        samples.append({
            "id": f"video_{index + 1:03}",
            "video": f"videos/{video_path.name}",
            "duration_seconds": round(duration, 3),
            "captions": {"positive": [row["caption"]], "negative": negatives[:5]},
            "source": {
                "dataset": "MSR-VTT test_1k",
                "repository": f"https://huggingface.co/datasets/{REPO_ID}",
                "video_id": row["video_id"],
                "url": row.get("url"),
                "category": row.get("category"),
                "segment_start": row["start time"],
                "segment_end": row["end time"],
            },
        })

    annotations = output / "annotations.json"
    annotations.write_text(json.dumps({
        "dataset": "MSR-VTT test_1k · 100-clip subset",
        "source": f"https://huggingface.co/datasets/{REPO_ID}",
        "split": "test_1k",
        "count": len(samples),
        "duration_filter_seconds": [minimum, maximum],
        "excluded_video_ids": sorted(EXCLUDED_VIDEO_IDS),
        "negative_caption_policy": "Five captions sampled from the other selected clips; retrieval uses each clip's positive caption.",
        "samples": samples,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(samples)} MSR-VTT clips: {annotations}", flush=True)
    return annotations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dataset/msrvtt_100")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--min-duration", type=float, default=15)
    parser.add_argument("--max-duration", type=float, default=30)
    args = parser.parse_args()
    if args.min_duration > args.max_duration:
        parser.error("--min-duration cannot exceed --max-duration")
    try:
        print(prepare(args.output, args.count, args.min_duration, args.max_duration))
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
