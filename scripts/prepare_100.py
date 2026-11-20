#!/usr/bin/env python3
"""Download a small Clotho audio-caption subset for local retrieval tests."""
import argparse
import io
import json
from pathlib import Path

import soundfile as sf
from datasets import Audio, load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "gijs/clotho"
SOURCE_URL = "https://huggingface.co/datasets/gijs/clotho"


def prepare(count: int = 100, split: str = "test", output: Path = ROOT / "dataset/audio_100") -> Path:
    if count < 2:
        raise ValueError("count must be at least 2 to measure retrieval")
    output = output.resolve()
    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows = load_dataset(DATASET_ID, split=split, streaming=True).cast_column(
        "audio", Audio(decode=False)
    )
    samples = []

    for index, row in enumerate(rows):
        if len(samples) >= count:
            break
        audio = row["audio"]
        if audio.get("bytes") is not None:
            source = io.BytesIO(audio["bytes"])
        else:
            source = audio["path"]
        try:
            waveform, sample_rate = sf.read(source, dtype="float32", always_2d=False)
        except (RuntimeError, TypeError):
            import librosa
            source = io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else audio["path"]
            waveform, sample_rate = librosa.load(source, sr=None, mono=True)
        sample_rate = int(sample_rate)
        filename = f"audio_{index + 1:03d}.wav"
        audio_path = audio_dir / filename
        sf.write(audio_path, waveform, sample_rate)
        captions = [str(row[f"caption_{i}"]).strip() for i in range(1, 6) if row.get(f"caption_{i}")]
        if not captions:
            audio_path.unlink(missing_ok=True)
            continue
        sample_id = str(row.get("file_name") or row.get("id") or f"clotho_{index + 1:04d}")
        samples.append({
            "id": sample_id,
            "audio": f"audio/{filename}",
            "duration_seconds": round(len(waveform) / sample_rate, 3),
            "captions": captions,
            "source": {"dataset": "Clotho v2", "split": split, "repository": SOURCE_URL},
        })
        print(f"Prepared {len(samples)}/{count}: {filename}")

    if len(samples) < 2:
        raise RuntimeError(f"Only {len(samples)} usable audio clips were found in {DATASET_ID} split={split}")
    manifest = output / "annotations.json"
    manifest.write_text(json.dumps({
        "dataset": "Clotho v2",
        "source": SOURCE_URL,
        "split": split,
        "count": len(samples),
        "caption_count": sum(len(sample["captions"]) for sample in samples),
        "license_note": "Clotho audio files retain individual Freesound licenses; captions are subject to the Clotho dataset terms. Keep downloaded assets out of GitHub.",
        "samples": samples,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(samples)} audio clips and {sum(len(s['captions']) for s in samples)} captions: {manifest}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--output", type=Path, default=ROOT / "dataset/audio_100")
    args = parser.parse_args()
    try:
        print(prepare(args.count, args.split, args.output))
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
