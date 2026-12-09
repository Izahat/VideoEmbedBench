from pathlib import Path
from types import MethodType
from typing import Sequence

import numpy as np

from ..contracts import EmbeddingBackend, TextEmbeddingExtractor, VideoEmbeddingExtractor


class Qwen8BEncoder(VideoEmbeddingExtractor, TextEmbeddingExtractor):
    def __init__(self, model_path: str | Path, device: str = "auto"):
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers.video_utils import read_video_decord

        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Qwen 8B supports auto, cuda, or cpu")
        use_cuda = device != "cpu" and torch.cuda.is_available()
        if device == "cuda" and not use_cuda:
            raise RuntimeError("CUDA is unavailable")
        # Leave VRAM for video processing and RAM for the operating system.
        max_memory = {"cpu": "6GiB"}
        if use_cuda:
            max_memory[0] = "5GiB"
        offload = Path(model_path) / "offload"
        offload.mkdir(parents=True, exist_ok=True)
        self.model = SentenceTransformer(
            str(model_path),
            model_kwargs={"dtype": torch.float16, "device_map": "auto",
                          "max_memory": max_memory, "offload_folder": str(offload)},
        )

        def fetch_videos(processor, videos, sample_indices_fn=None):
            if isinstance(videos, list):
                return list(zip(*(fetch_videos(processor, video, sample_indices_fn) for video in videos)))
            return read_video_decord(videos, sample_indices_fn)

        processor = self.model[0].processor.video_processor
        processor.fps = None
        processor.fetch_videos = MethodType(fetch_videos, processor)

    def encode_videos(self, videos: Sequence[Path]) -> np.ndarray:
        from tqdm.auto import tqdm

        result = np.asarray([
            self.model.encode([{"video": str(Path(path).resolve())}],
                              batch_size=1, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False,
                              processing_kwargs={"video": {"num_frames": 16, "cap_pixels_per_frame": True}})[0]
            for path in tqdm(videos, desc="Encoding videos")
        ], dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Qwen 8B produced non-finite video embeddings")
        return result

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        result = np.asarray(self.model.encode(
            list(texts), batch_size=1, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=True,
        ), dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Qwen 8B produced non-finite text embeddings")
        return result


def create_qwen8b_backend(model_path: str | Path, device: str = "auto") -> EmbeddingBackend:
    model = Qwen8BEncoder(model_path, device)
    return EmbeddingBackend("Qwen3-VL-Embedding-8B (FP16)", model, model)
