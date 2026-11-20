import json
from pathlib import Path

import numpy as np

from video_embed_bench.contracts import AudioEmbeddingBackend, AudioSample
from video_embed_bench.dataset import load_audio_annotations
from video_embed_bench.evaluation import evaluate_audio


class FixedAudio:
    def encode_audios(self, audios):
        return np.eye(len(audios), dtype=np.float32)


class FixedCaption:
    def encode_texts(self, texts):
        return np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)


def test_audio_retrieval_accepts_any_of_multiple_positive_captions(tmp_path):
    paths = [tmp_path / "a.wav", tmp_path / "b.wav"]
    for path in paths:
        path.touch()
    samples = [
        AudioSample("a", paths[0], ("first caption", "second caption"), 2.0),
        AudioSample("b", paths[1], ("third caption",), 2.0),
    ]

    result = evaluate_audio(samples, AudioEmbeddingBackend("fixed", FixedAudio(), FixedCaption()))

    assert result.sample_count == 2
    assert result.query_count == 3
    assert result.top1_accuracy == 1.0
    assert result.recall_at_5 == 1.0
    assert result.mean_reciprocal_rank == 1.0


def test_audio_manifest_resolves_paths_relative_to_manifest(tmp_path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    audio = audio_dir / "clip.wav"
    audio.touch()
    manifest = tmp_path / "annotations.json"
    manifest.write_text(json.dumps({
        "samples": [{
            "id": "clip-1",
            "audio": "audio/clip.wav",
            "duration_seconds": 3.0,
            "captions": ["first caption", "second caption"],
        }]
    }), encoding="utf-8")

    sample = load_audio_annotations(manifest)[0]

    assert sample.sample_id == "clip-1"
    assert sample.audio_path == audio.resolve()
    assert sample.captions == ("first caption", "second caption")
