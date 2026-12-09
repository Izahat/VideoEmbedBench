from pathlib import Path

import numpy as np
import pytest

from video_embed_bench.models.qwen8b import Qwen8BEncoder


def test_qwen8b_encodes_video_and_text_and_rejects_nan():
    class Model:
        def encode(self, inputs, **kwargs):
            assert kwargs["batch_size"] == 1
            if isinstance(inputs[0], dict):
                assert Path(inputs[0]["video"]).is_absolute()
            return np.ones((len(inputs), 4096), dtype=np.float32)

    encoder = Qwen8BEncoder.__new__(Qwen8BEncoder)
    encoder.model = Model()
    assert encoder.encode_videos([Path("video.mp4")]).shape == (1, 4096)
    assert encoder.encode_texts(["caption"]).shape == (1, 4096)
    encoder.model.encode = lambda inputs, **kwargs: np.full((len(inputs), 4096), np.nan)
    with pytest.raises(ValueError, match="non-finite"):
        encoder.encode_texts(["caption"])
