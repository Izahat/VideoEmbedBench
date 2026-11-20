import json
from pathlib import Path
from typing import Iterable

from .contracts import AudioSample, VideoSample


def load_manifest(path: Path) -> list[VideoSample]:
    path = Path(path).resolve()
    samples: list[VideoSample] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        item = json.loads(raw)
        video_path = Path(item["video_path"])
        if not video_path.is_absolute():
            video_path = (path.parent.parent / video_path).resolve()
        samples.append(VideoSample(
            sample_id=str(item["id"]),
            video_path=video_path,
            caption=str(item["caption"]),
            duration_seconds=float(item["duration_seconds"]),
        ))
    return samples


def load_annotations(path: Path) -> list[VideoSample]:
    """Load the MSR-VTT annotations.json retrieval format."""
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = []
    for item in payload["samples"]:
        video_path = Path(item["video"])
        if not video_path.is_absolute():
            video_path = (path.parent / video_path).resolve()
        samples.append(VideoSample(
            sample_id=str(item["id"]),
            video_path=video_path,
            caption=str(item["captions"]["positive"][0]),
            duration_seconds=float(item["duration_seconds"]),
        ))
    return samples


def load_dataset(path: Path) -> list[VideoSample]:
    path = Path(path)
    return load_annotations(path) if path.suffix.lower() == ".json" else load_manifest(path)


def load_audio_annotations(path: Path) -> list[AudioSample]:
    """Load an audio-caption retrieval manifest produced by prepare_100.py."""
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = []
    for item in payload["samples"]:
        audio_path = Path(item["audio"])
        if not audio_path.is_absolute():
            audio_path = (path.parent / audio_path).resolve()
        captions = tuple(str(caption) for caption in item["captions"] if caption)
        if not captions:
            raise ValueError(f"Audio sample {item.get('id')} has no captions")
        samples.append(AudioSample(
            sample_id=str(item["id"]),
            audio_path=audio_path,
            captions=captions,
            duration_seconds=float(item["duration_seconds"]),
        ))
    return samples


def write_manifest(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
