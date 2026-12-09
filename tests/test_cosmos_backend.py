from types import SimpleNamespace

import numpy as np
import torch

from video_embed_bench.models.cosmos import (
    CosmosEmbed1Encoder,
    _find_pruneable_heads_and_indices,
    _invert_attention_mask,
    _get_head_mask,
)


def test_cosmos_legacy_pruning_helper_handles_already_pruned_heads():
    heads, indices = _find_pruneable_heads_and_indices([2], 3, 2, {1})

    assert heads == {2}
    assert indices.tolist() == [0, 1, 4, 5]


def test_cosmos_legacy_attention_masks():
    model = SimpleNamespace(dtype=torch.float16)
    inverted = _invert_attention_mask(model, torch.tensor([[1, 0]]))
    assert inverted.shape == (1, 1, 1, 2)
    assert inverted[0, 0, 0, 0] == 0
    assert inverted[0, 0, 0, 1] == torch.finfo(torch.float16).min
    assert _get_head_mask(model, None, 2) == [None, None]
    assert _get_head_mask(model, torch.tensor([1, 0]), 2).shape == (2, 1, 2, 1, 1)


def test_cosmos_text_encoder_batches_and_returns_float32_embeddings():
    class Processor:
        def __call__(self, text):
            return {
                "input_ids": torch.ones((len(text), 2), dtype=torch.long),
                "attention_mask": torch.ones((len(text), 2), dtype=torch.long),
            }

    class Model:
        def __init__(self):
            self.batch_sizes = []
            self.mask_dtypes = []

        def get_text_embeddings(self, input_ids, attention_mask):
            self.batch_sizes.append(len(input_ids))
            self.mask_dtypes.append(attention_mask.dtype)
            return SimpleNamespace(text_proj=torch.ones((len(input_ids), 768)))

    encoder = CosmosEmbed1Encoder.__new__(CosmosEmbed1Encoder)
    encoder.torch = torch
    encoder.device = "cpu"
    encoder.dtype = torch.float16
    encoder.processor = Processor()
    encoder.model = Model()

    embeddings = encoder.encode_texts([f"caption {i}" for i in range(17)])

    assert embeddings.shape == (17, 768)
    assert embeddings.dtype == np.float32
    assert encoder.model.batch_sizes == [16, 1]
    assert encoder.model.mask_dtypes == [torch.float16, torch.float16]
