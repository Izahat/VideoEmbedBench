import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .contracts import EmbeddingBackend, VideoSample


@dataclass
class EvaluationResult:
    backend: str
    sample_count: int
    top1_accuracy: float
    recall_at_5: float
    mean_reciprocal_rank: float
    similarities: list[list[float]]
    sample_ids: list[str]
    captions: list[str]


def evaluate(samples: list[VideoSample], backend: EmbeddingBackend) -> EvaluationResult:
    if not samples:
        raise ValueError("The dataset has no samples")
    missing = [str(s.video_path) for s in samples if not s.video_path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing video files (first 3): {missing[:3]}")

    videos = np.asarray(backend.video.encode_videos([s.video_path for s in samples]), dtype=np.float32)
    texts = np.asarray(backend.text.encode_texts([s.caption for s in samples]), dtype=np.float32)
    if videos.ndim != 2 or texts.ndim != 2 or len(videos) != len(samples) or len(texts) != len(samples):
        raise ValueError("Encoders must return 2D arrays with one row per input")
    if videos.shape[1] != texts.shape[1]:
        raise ValueError(f"Embedding dimensions differ: video={videos.shape[1]}, text={texts.shape[1]}")
    videos /= np.maximum(np.linalg.norm(videos, axis=1, keepdims=True), 1e-12)
    texts /= np.maximum(np.linalg.norm(texts, axis=1, keepdims=True), 1e-12)
    similarities = texts @ videos.T
    order = np.argsort(-similarities, axis=1)
    ranks = np.argmax(order == np.arange(len(samples))[:, None], axis=1) + 1
    return EvaluationResult(
        backend=backend.name,
        sample_count=len(samples),
        top1_accuracy=float(np.mean(ranks == 1)),
        recall_at_5=float(np.mean(ranks <= min(5, len(samples)))),
        mean_reciprocal_rank=float(np.mean(1.0 / ranks)),
        similarities=similarities.tolist(),
        sample_ids=[s.sample_id for s in samples],
        captions=[s.caption for s in samples],
    )


def save_result(result: EvaluationResult, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{result.backend.lower().replace(' ', '-')}-results.json"
    path.write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
    return path
