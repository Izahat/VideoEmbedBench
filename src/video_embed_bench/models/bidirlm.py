from pathlib import Path
from types import MethodType
from typing import Sequence

import numpy as np

from ..contracts import AudioEmbeddingExtractor, EmbeddingBackend, TextEmbeddingExtractor, VideoEmbeddingExtractor


class BidirLMVideoEncoder(VideoEmbeddingExtractor, TextEmbeddingExtractor):
    """Encode videos natively with timestamps or as a mean of independent frames."""

    def __init__(
        self,
        model_path: str | Path,
        frames: int = 16,
        device: str = "auto",
        video_mode: str = "native",
    ):
        import torch
        from sentence_transformers import SentenceTransformer

        if video_mode not in {"native", "frame-mean"}:
            raise ValueError("video_mode must be 'native' or 'frame-mean'")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        # The checkpoint has 2.5B parameters. Loading in the default FP32 and
        # moving to CUDA afterwards briefly needs far more than 8 GB. Select
        # the reduced dtype before loading so the full FP32 copy is never
        # materialized on the GPU.
        dtype = torch.float32
        if device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = SentenceTransformer(
            str(model_path),
            trust_remote_code=True,
            device=device,
            model_kwargs={"torch_dtype": dtype},
        )
        self.frames = frames
        self.video_mode = video_mode
        if video_mode == "native":
            self._configure_native_video()

    def _configure_native_video(self) -> None:
        """Use Decord for sampling and preserve frame indices for model timestamps."""
        from transformers.video_utils import read_video_decord

        video_processor = self.model[0].processor.video_processor
        # Select a fixed number of frames instead of the checkpoint's 2-fps default.
        video_processor.fps = None

        def fetch_videos(processor, videos, sample_indices_fn=None):
            if isinstance(videos, list):
                decoded = [fetch_videos(processor, video, sample_indices_fn) for video in videos]
                return list(zip(*decoded))
            return read_video_decord(videos, sample_indices_fn)

        video_processor.fetch_videos = MethodType(fetch_videos, video_processor)

    def encode_videos(self, videos: Sequence[Path]) -> np.ndarray:
        if self.video_mode == "native":
            return self._encode_native_videos(videos)
        return self._encode_frame_mean_videos(videos)

    def _encode_native_videos(self, videos: Sequence[Path]) -> np.ndarray:
        vectors = []
        for path in videos:
            vector = self.model.encode(
                [{"video": str(Path(path).resolve())}],
                batch_size=1,
                normalize_embeddings=True,
                show_progress_bar=False,
                processing_kwargs={"video": {"num_frames": self.frames}},
            )
            vectors.append(np.asarray(vector[0], dtype=np.float32))
        return np.asarray(vectors, dtype=np.float32)

    def _encode_frame_mean_videos(self, videos: Sequence[Path]) -> np.ndarray:
        import cv2
        from PIL import Image

        vectors = []
        for path in videos:
            capture = cv2.VideoCapture(str(path))
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                capture.release()
                raise ValueError(f"Could not read video: {path}")
            indices = np.linspace(0, total - 1, min(self.frames, total), dtype=int)
            images = []
            for index in indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = capture.read()
                if ok:
                    images.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            capture.release()
            if not images:
                raise ValueError(f"Could not decode frames from {path}")
            frame_vectors = self.model.encode(
                images,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vector = np.asarray(frame_vectors, dtype=np.float32).mean(axis=0)
            vector /= max(float(np.linalg.norm(vector)), 1e-12)
            vectors.append(vector)
        return np.asarray(vectors, dtype=np.float32)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                list(texts), convert_to_numpy=True, normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )


def create_bidirlm_backend(
    model_path: str | Path,
    frames: int = 16,
    device: str = "auto",
    video_mode: str = "native",
) -> EmbeddingBackend:
    model = BidirLMVideoEncoder(
        model_path=model_path, frames=frames, device=device, video_mode=video_mode
    )
    method = "native video with timestamps" if video_mode == "native" else "sampled-frame mean"
    return EmbeddingBackend(f"BidirLM-Omni-2.5B ({method})", model, model)


class BidirLMAudioEncoder(AudioEmbeddingExtractor, TextEmbeddingExtractor):
    """Encode audio clips and text in BidirLM's shared embedding space."""

    def __init__(self, model_path: str | Path, device: str = "auto"):
        import torch
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float32
        if device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = SentenceTransformer(
            str(model_path), trust_remote_code=True, device=device,
            model_kwargs={"torch_dtype": dtype},
        )

    def encode_audios(self, audios: Sequence[Path]) -> np.ndarray:
        import soundfile as sf

        vectors = []
        for path in audios:
            waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
            if waveform.ndim == 2:
                waveform = waveform.mean(axis=1)
            vector = self.model.encode(
                [{"array": waveform, "sampling_rate": int(sample_rate)}],
                convert_to_numpy=True, normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors.append(np.asarray(vector[0], dtype=np.float32))
        return np.asarray(vectors, dtype=np.float32)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                list(texts), convert_to_numpy=True, normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )


def create_bidirlm_audio_backend(model_path: str | Path, device: str = "auto"):
    from ..contracts import AudioEmbeddingBackend

    model = BidirLMAudioEncoder(model_path, device)
    return AudioEmbeddingBackend("BidirLM-Omni-2.5B audio", model, model)
