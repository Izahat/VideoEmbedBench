#!/usr/bin/env python3
"""Prepare the local video and audio datasets used by VideoEmbedBench."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def manifest_is_complete(manifest: Path, count: int, media_key: str) -> bool:
    """Check the expected number of rows and that every referenced file exists."""
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        samples = payload.get("samples", [])
        if len(samples) != count:
            return False
        for sample in samples:
            media = Path(sample[media_key])
            if not media.is_absolute():
                media = manifest.parent / media
            if not media.is_file():
                return False
        return True
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return False


def run(label: str, script: str, *args: str) -> None:
    command = [sys.executable, str(ROOT / "scripts" / script), *args]
    print(f"\n=== {label} ===", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-prepare existing datasets.")
    args = parser.parse_args()

    msrvtt_100 = ROOT / "dataset/msrvtt_100/annotations.json"
    msrvtt_19 = ROOT / "dataset/msrvtt_19/annotations.json"
    audio_100 = ROOT / "dataset/audio_100/annotations.json"

    if args.force or not manifest_is_complete(msrvtt_100, 100, "video"):
        run("MSR-VTT 100 videos", "prepare_100_msrvtt.py")
    else:
        print(f"MSR-VTT 100 already prepared: {msrvtt_100}", flush=True)

    if args.force or not manifest_is_complete(msrvtt_19, 19, "video"):
        run(
            "MSR-VTT 19-video subset", "prepare_msrvtt_subset.py",
            "--source", str(msrvtt_100), "--output", str(msrvtt_19), "--count", "19",
        )
    else:
        print(f"MSR-VTT 19 already prepared: {msrvtt_19}", flush=True)

    if args.force or not manifest_is_complete(audio_100, 100, "audio"):
        run("Clotho audio 100 clips", "prepare_100.py")
    else:
        print(f"Clotho audio 100 already prepared: {audio_100}", flush=True)

    print("\nAll requested datasets are ready.", flush=True)


if __name__ == "__main__":
    main()
