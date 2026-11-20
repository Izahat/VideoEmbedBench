import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .contracts import AudioEmbeddingBackend, AudioSample, EmbeddingBackend, VideoSample


@dataclass
class EvaluationResult:
    backend: str
    sample_count: int
    top1_accuracy: float
    recall_at_5: float
    mean_reciprocal_rank: float
    similarities: list[list[float]] | None
    sample_ids: list[str]
    captions: list[str]


@dataclass
class AudioEvaluationResult:
    backend: str
    sample_count: int
    query_count: int
    top1_accuracy: float
    recall_at_5: float
    mean_reciprocal_rank: float
    similarities: list[list[float]] | None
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
    scores = texts @ videos.T
    # Compute exact retrieval ranks in row blocks. This avoids allocating a
    # full argsort matrix (another N×N array) for the 10K-video corpus.
    positive_scores = scores[np.arange(len(samples)), np.arange(len(samples))]
    candidate_indices = np.arange(len(samples))
    ranks = np.empty(len(samples), dtype=np.int64)
    block_size = 128
    for start in range(0, len(samples), block_size):
        stop = min(start + block_size, len(samples))
        block = scores[start:stop]
        positives = positive_scores[start:stop, None]
        earlier_tie = candidate_indices[None, :] < candidate_indices[start:stop, None]
        ranks[start:stop] = 1 + np.count_nonzero(
            (block > positives) | ((block == positives) & earlier_tie), axis=1
        )
    # Similarity matrices are useful for inspecting small runs, but become
    # unwieldy at full-corpus scale. The metrics remain exact for every size.
    similarity_matrix = scores.tolist() if len(samples) <= 1000 else None
    return EvaluationResult(
        backend=backend.name,
        sample_count=len(samples),
        top1_accuracy=float(np.mean(ranks == 1)),
        recall_at_5=float(np.mean(ranks <= min(5, len(samples)))),
        mean_reciprocal_rank=float(np.mean(1.0 / ranks)),
        similarities=similarity_matrix,
        sample_ids=[s.sample_id for s in samples],
        captions=[s.caption for s in samples],
    )


def evaluate_audio(samples: list[AudioSample], backend: AudioEmbeddingBackend) -> AudioEvaluationResult:
    """Rank audio clips against their five captions, treating any caption as a match."""
    if not samples:
        raise ValueError("The audio dataset has no samples")
    missing = [str(sample.audio_path) for sample in samples if not sample.audio_path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing audio files (first 3): {missing[:3]}")

    audios = np.asarray(backend.audio.encode_audios([sample.audio_path for sample in samples]), dtype=np.float32)
    query_captions = [caption for sample in samples for caption in sample.captions]
    targets = np.repeat(np.arange(len(samples)), [len(sample.captions) for sample in samples])
    texts = np.asarray(backend.text.encode_texts(query_captions), dtype=np.float32)
    if audios.ndim != 2 or texts.ndim != 2 or len(audios) != len(samples) or len(texts) != len(query_captions):
        raise ValueError("Audio and text encoders must return 2D arrays with one row per input")
    if audios.shape[1] != texts.shape[1]:
        raise ValueError(f"Embedding dimensions differ: audio={audios.shape[1]}, text={texts.shape[1]}")
    audios /= np.maximum(np.linalg.norm(audios, axis=1, keepdims=True), 1e-12)
    texts /= np.maximum(np.linalg.norm(texts, axis=1, keepdims=True), 1e-12)
    scores = texts @ audios.T
    target_scores = scores[np.arange(len(query_captions)), targets]
    ranks = 1 + np.count_nonzero(scores > target_scores[:, None], axis=1)
    return AudioEvaluationResult(
        backend=backend.name,
        sample_count=len(samples),
        query_count=len(query_captions),
        top1_accuracy=float(np.mean(ranks == 1)),
        recall_at_5=float(np.mean(ranks <= min(5, len(samples)))),
        mean_reciprocal_rank=float(np.mean(1.0 / ranks)),
        similarities=scores.tolist() if len(samples) <= 1000 else None,
        sample_ids=[sample.sample_id for sample in samples],
        captions=query_captions,
    )


def save_result(result: EvaluationResult, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{result.backend.lower().replace(' ', '-')}-results.json"
    path.write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def save_audio_result(result: AudioEvaluationResult, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{result.backend.lower().replace(' ', '-')}-audio-results.json"
    path.write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
    return path
