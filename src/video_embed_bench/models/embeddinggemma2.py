from pathlib import Path
from types import MethodType
from typing import Sequence

import numpy as np

from ..contracts import EmbeddingBackend, TextEmbeddingExtractor, VideoEmbeddingExtractor


class EmbeddingGemma2Encoder(VideoEmbeddingExtractor, TextEmbeddingExtractor):
    def __init__(self, model_path: str | Path, device: str = "auto"):
        import torch
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
        self.model = SentenceTransformer(
            str(model_path), device=device,
            model_kwargs={"torch_dtype": self.dtype},
            config_kwargs={"audio_config": None},
        )
        from transformers.video_utils import read_video_decord

        def fetch_videos(processor, videos, sample_indices_fn=None):
            if isinstance(videos, list):
                return list(zip(*(fetch_videos(processor, video, sample_indices_fn) for video in videos)))
            return read_video_decord(videos, sample_indices_fn)

        video_processor = self.model[0].processor.video_processor
        video_processor.fetch_videos = MethodType(fetch_videos, video_processor)

    def encode_videos(self, videos: Sequence[Path]) -> np.ndarray:
        embeddings = []
        for path in videos:
            vector = self.model.encode(
                [{"video": str(Path(path).resolve())}],
                batch_size=1, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            )
            embeddings.append(vector[0])
        result = np.asarray(embeddings, dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError("EmbeddingGemma 2 produced non-finite video embeddings")
        return result

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        result = np.asarray(self.model.encode(
            list(texts), prompt_name="SearchQuery", batch_size=16,
            normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
        ), dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError("EmbeddingGemma 2 produced non-finite text embeddings")
        return result


def create_embeddinggemma2_backend(model_path: str | Path, device: str = "auto") -> EmbeddingBackend:
    model = EmbeddingGemma2Encoder(model_path, device)
    return EmbeddingBackend("EmbeddingGemma 2", model, model)
