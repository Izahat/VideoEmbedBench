from pathlib import Path
from types import MethodType
from typing import Sequence

import numpy as np

from ..contracts import EmbeddingBackend, TextEmbeddingExtractor, VideoEmbeddingExtractor


def _find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
    import torch

    heads = set(heads) - already_pruned_heads
    mask = torch.ones(n_heads, head_size)
    for head in heads:
        head -= sum(1 for pruned in already_pruned_heads if pruned < head)
        mask[head] = 0
    keep = mask.view(-1).contiguous().eq(1)
    return heads, torch.arange(len(keep))[keep]


def _install_transformers_compat():
    import transformers.pytorch_utils as pytorch_utils

    if not hasattr(pytorch_utils, "find_pruneable_heads_and_indices"):
        pytorch_utils.find_pruneable_heads_and_indices = _find_pruneable_heads_and_indices


def _invert_attention_mask(model, mask):
    import torch

    if mask.dim() == 2:
        mask = mask[:, None, None, :]
    elif mask.dim() == 3:
        mask = mask[:, None, :, :]
    else:
        raise ValueError(f"Unsupported attention mask shape: {tuple(mask.shape)}")
    mask = mask.to(dtype=model.dtype)
    return (1.0 - mask) * torch.finfo(model.dtype).min


def _get_head_mask(model, head_mask, num_hidden_layers):
    if head_mask is None:
        return [None] * num_hidden_layers
    if head_mask.dim() == 1:
        head_mask = head_mask[None, None, :, None, None].expand(num_hidden_layers, -1, -1, -1, -1)
    elif head_mask.dim() == 2:
        head_mask = head_mask[:, None, :, None, None]
    else:
        raise ValueError(f"Unsupported head mask shape: {tuple(head_mask.shape)}")
    return head_mask.to(dtype=model.dtype)


class CosmosEmbed1Encoder(VideoEmbeddingExtractor, TextEmbeddingExtractor):
    """Encode eight sampled video frames and text in Cosmos Embed1 space."""

    def __init__(self, model_path: str | Path, device: str = "auto"):
        import torch
        from transformers import AutoProcessor
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        _install_transformers_compat()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch = torch
        self.device = device
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        model_class = get_class_from_dynamic_module(
            "modeling_embed1.CosmosEmbed1", str(model_path)
        )
        original_init = model_class.__init__

        def compatible_init(model, config):
            original_init(model, config)
            # NVIDIA's checkpoint stores these scalar parameters as shape [1].
            for name in ("logit_scale", "logit_bias"):
                parameter = getattr(model, name)
                setattr(model, name, torch.nn.Parameter(parameter.reshape(1)))
            model.post_init()

        model_class.__init__ = compatible_init
        try:
            self.model = model_class.from_pretrained(
                str(model_path),
                dtype=self.dtype,
                low_cpu_mem_usage=True,
            ).to(device).eval()
        finally:
            model_class.__init__ = original_init
        # These non-persistent buffers are created on meta during model loading.
        self.model.normalization_mean.copy_(torch.tensor(
            [0.485, 0.456, 0.406], device=device, dtype=self.dtype
        ).view(1, 1, 3, 1, 1))
        self.model.normalization_std.copy_(torch.tensor(
            [0.229, 0.224, 0.225], device=device, dtype=self.dtype
        ).view(1, 1, 3, 1, 1))
        bert = self.model.qformer.bert
        if not hasattr(bert, "invert_attention_mask"):
            bert.invert_attention_mask = MethodType(_invert_attention_mask, bert)
        if not hasattr(bert, "get_head_mask"):
            bert.get_head_mask = MethodType(_get_head_mask, bert)
        self.processor = AutoProcessor.from_pretrained(
            str(model_path), trust_remote_code=True
        )

    def encode_videos(self, videos: Sequence[Path]) -> np.ndarray:
        import decord

        vectors = []
        for path in videos:
            reader = decord.VideoReader(str(path), ctx=decord.cpu(0))
            if len(reader) == 0:
                raise ValueError(f"Could not read video: {path}")
            frame_ids = np.linspace(0, len(reader) - 1, 8).round().astype(int)
            frames = reader.get_batch(frame_ids.tolist()).asnumpy()
            batch = np.transpose(frames[None, ...], (0, 1, 4, 2, 3))
            inputs = self.processor(videos=batch).to(self.device, dtype=self.dtype)
            with self.torch.inference_mode():
                embedding = self.model.get_video_embeddings(**inputs).visual_proj
            if not self.torch.isfinite(embedding).all():
                raise ValueError(f"Cosmos produced non-finite video embeddings for {path}")
            vectors.append(embedding[0].float().cpu().numpy())
        return np.asarray(vectors, dtype=np.float32)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), 16):
            inputs = self.processor(text=list(texts[start:start + 16]))
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            inputs["attention_mask"] = inputs["attention_mask"].to(self.dtype)
            with self.torch.inference_mode():
                embedding = self.model.get_text_embeddings(**inputs).text_proj
            if not self.torch.isfinite(embedding).all():
                raise ValueError("Cosmos produced non-finite text embeddings")
            vectors.append(embedding.float().cpu().numpy())
        return np.concatenate(vectors, axis=0) if vectors else np.empty((0, 768), dtype=np.float32)


def create_cosmos_backend(model_path: str | Path, device: str = "auto") -> EmbeddingBackend:
    model = CosmosEmbed1Encoder(model_path, device)
    precision = "FP16" if model.dtype == model.torch.float16 else "FP32"
    return EmbeddingBackend(f"Cosmos-Embed1-448p-anomaly-detection ({precision})", model, model)
