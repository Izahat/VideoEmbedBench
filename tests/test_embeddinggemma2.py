import numpy as np

from video_embed_bench.models.embeddinggemma2 import EmbeddingGemma2Encoder


def test_search_captions_use_query_prompt():
    class Model:
        def encode(self, texts, **kwargs):
            assert kwargs["prompt_name"] == "SearchQuery"
            return np.ones((len(texts), 768), dtype=np.float32)

    encoder = EmbeddingGemma2Encoder.__new__(EmbeddingGemma2Encoder)
    encoder.model = Model()
    assert encoder.encode_texts(["a video caption"]).shape == (1, 768)
