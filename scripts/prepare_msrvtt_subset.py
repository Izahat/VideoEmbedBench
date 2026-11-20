#!/usr/bin/env python3
"""Create a smaller MSR-VTT manifest that reuses videos from a prepared set."""
import argparse
import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare(source: Path, output: Path, count: int = 19, seed: int = 2026) -> Path:
    source = source.resolve()
    output = output.resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    source_samples = payload.get("samples", [])
    if count < 2:
        raise ValueError("count must be at least 2 for retrieval evaluation")
    if count > len(source_samples):
        raise ValueError(f"Requested {count} clips but source contains {len(source_samples)}")

    rng = random.Random(seed)
    # Stable sampling avoids bias from always taking the first entries.
    selected = sorted(rng.sample(source_samples, count), key=lambda sample: sample["id"])
    selected_captions = [sample["captions"]["positive"][0] for sample in selected]

    output.parent.mkdir(parents=True, exist_ok=True)
    samples = []
    for index, original in enumerate(selected, start=1):
        item = dict(original)
        item["id"] = f"video_{index:03}"
        # Resolve original video paths against the source manifest, then store
        # a relative reference so the subset shares media with the full set.
        old_video = Path(original["video"])
        absolute_video = old_video if old_video.is_absolute() else source.parent / old_video
        if not absolute_video.is_file():
            raise FileNotFoundError(f"Source video is missing: {absolute_video}")
        item["video"] = Path(os.path.relpath(absolute_video, output.parent)).as_posix()
        item["captions"] = {
            "positive": [original["captions"]["positive"][0]],
            "negative": [caption for caption in selected_captions
                         if caption != original["captions"]["positive"][0]][:5],
        }
        samples.append(item)

    result = {
        **{key: value for key, value in payload.items() if key != "samples"},
        "dataset": f"MSR-VTT · {count}-clip subset of {payload.get('dataset', 'prepared dataset')}",
        "count": count,
        "subset_source": str(source),
        "subset_seed": seed,
        "samples": samples,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {count}-clip subset manifest: {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "dataset/msrvtt_100/annotations.json")
    parser.add_argument("--output", type=Path, default=ROOT / "dataset/msrvtt_19/annotations.json")
    parser.add_argument("--count", type=int, default=19)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    try:
        prepare(args.source, args.output, args.count, args.seed)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(str(error))
