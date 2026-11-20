from pathlib import Path
from typing import Sequence

import numpy as np

from ..contracts import EmbeddingBackend, TextEmbeddingExtractor, VideoEmbeddingExtractor


class R3D18VideoEncoder(VideoEmbeddingExtractor):
    """Kinetics-400 pretrained 3D CNN classifier scores, retaining time dimension."""

    def __init__(self, device: str = "auto", frames: int = 16):
        import torch
        from torchvision.models.video import R3D_18_Weights, r3d_18
        self.torch = torch
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        weights = R3D_18_Weights.DEFAULT
        self.categories = weights.meta["categories"]
        self.transform = weights.transforms()
        self.frames = frames
        self.model = r3d_18(weights=weights).to(self.device).eval()

    def encode_videos(self, videos: Sequence[Path]) -> np.ndarray:
        import cv2
        torch = self.torch
        logits = []
        for path in videos:
            capture = cv2.VideoCapture(str(path))
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                capture.release()
                raise ValueError(f"Could not read video: {path}")
            indices = np.linspace(0, total - 1, self.frames, dtype=int)
            frames = []
            for idx in indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = capture.read()
                if not ok:
                    continue
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            capture.release()
            if not frames:
                raise ValueError(f"Could not decode frames from {path}")
            # TorchVision's R3D transforms accept (T, C, H, W) and return
            # (C, T, H, W), which is what the classifier expects after batching.
            clip = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
            clip = self.transform(clip).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                logits.append(self.model(clip).cpu().numpy()[0])
            del clip
        return np.asarray(logits)


class KineticsLabelTextEncoder(TextEmbeddingExtractor):
    """Map text into Kinetics label space using sentence-transformer prototypes."""

    def __init__(self, categories: Sequence[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.prototypes = self.model.encode([f"A video of {name}." for name in categories], normalize_embeddings=True)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        embeddings = self.model.encode(list(texts), normalize_embeddings=True)
        return np.asarray(embeddings @ self.prototypes.T, dtype=np.float32)


def create_r3d_backend(device: str = "auto", frames: int = 16) -> EmbeddingBackend:
    video = R3D18VideoEncoder(device=device, frames=frames)
    text = KineticsLabelTextEncoder(video.categories)
    return EmbeddingBackend("R3D-18 + SentenceTransformer", video, text)
