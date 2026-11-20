from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class VideoSample:
    sample_id: str
    video_path: Path
    caption: str
    duration_seconds: float


class VideoEmbeddingExtractor(ABC):
    """Plug-in contract for turning videos into vectors."""

    @abstractmethod
    def encode_videos(self, videos: Sequence[Path]) -> np.ndarray:
        """Return an (N, D) array in the matching text encoder's vector space."""


class TextEmbeddingExtractor(ABC):
    """Plug-in contract for turning text into vectors."""

    @abstractmethod
    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (N, D) array in the matching video encoder's vector space."""


@dataclass
class EmbeddingBackend:
    name: str
    video: VideoEmbeddingExtractor
    text: TextEmbeddingExtractor

