import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from ..contracts import EmbeddingBackend, TextEmbeddingExtractor, VideoEmbeddingExtractor


class Qwen3VLEmbeddingBackend(VideoEmbeddingExtractor, TextEmbeddingExtractor):
    """Qwen3-VL's shared multimodal embedding space for text and video."""

    def __init__(self, model_path: str | Path, max_frames: int = 16):
        # Avoid the torchvision/av metadata_errors mismatch seen in some
        # environments. qwen-vl-utils falls back to torchvision if decord fails.
        os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")
        source_root = Path(__file__).resolve().parents[3] / "help_files" / "Qwen3-VL-Embedding"
        if not source_root.exists():
            raise FileNotFoundError("Qwen helper source missing at help_files/Qwen3-VL-Embedding")
        sys.path.insert(0, str(source_root))
        from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
        self.model = Qwen3VLEmbedder(
            model_name_or_path=str(model_path), max_frames=max_frames,
            torch_dtype="auto",
        )

    def encode_videos(self, videos: Sequence[Path]) -> np.ndarray:
        # Process one clip at a time to keep the memory footprint predictable.
        chunks = [self.model.process([{"video": str(Path(path).resolve())}]) for path in videos]
        vectors = self._as_numpy(chunks)
        return vectors

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        chunks = [self.model.process([{"text": text} for text in texts[i:i + 16]]) for i in range(0, len(texts), 16)]
        return self._as_numpy(chunks)

    @staticmethod
    def _as_numpy(chunks) -> np.ndarray:
        # NumPy cannot expose PyTorch bfloat16 tensors as arrays. Convert model
        # outputs explicitly to float32 before crossing the framework boundary.
        rows = [chunk.detach().float().cpu().numpy() if hasattr(chunk, "detach") else np.asarray(chunk, dtype=np.float32) for chunk in chunks]
        return np.concatenate(rows, axis=0) if rows else np.empty((0, 0), dtype=np.float32)


def create_qwen_backend(model_path: str | Path, max_frames: int = 16) -> EmbeddingBackend:
    model = Qwen3VLEmbeddingBackend(model_path, max_frames)
    return EmbeddingBackend("Qwen3-VL-Embedding-2B", model, model)
