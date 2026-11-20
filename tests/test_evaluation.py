import json
from pathlib import Path

import numpy as np
import pytest

from video_embed_bench.contracts import EmbeddingBackend, TextEmbeddingExtractor, VideoEmbeddingExtractor, VideoSample
from video_embed_bench.dataset import load_annotations, load_manifest
from video_embed_bench.evaluation import evaluate


class FixedVideo(VideoEmbeddingExtractor):
    def encode_videos(self, videos):
        return np.eye(len(videos), dtype=np.float32)


class FixedText(TextEmbeddingExtractor):
    def encode_texts(self, texts):
        return np.eye(len(texts), dtype=np.float32)


def test_manifest_loads_paths_relative_to_project(tmp_path):
    (tmp_path / "data/videos").mkdir(parents=True)
    manifest = tmp_path / "data/manifest.jsonl"
    manifest.write_text(json.dumps({"id": "a", "video_path": "data/videos/a.mp4", "caption": "a clip", "duration_seconds": 15}) + "\n")
    sample = load_manifest(manifest)[0]
    assert sample.sample_id == "a"
    assert sample.video_path == tmp_path / "data/videos/a.mp4"


def test_matching_embeddings_score_perfect_retrieval(tmp_path):
    paths = []
    for name in ("a.mp4", "b.mp4"):
        path = tmp_path / name
        path.touch()
        paths.append(path)
    samples = [VideoSample(str(i), path, f"clip {i}", 15) for i, path in enumerate(paths)]
    result = evaluate(samples, EmbeddingBackend("fixed", FixedVideo(), FixedText()))
    assert result.top1_accuracy == 1.0
    assert result.recall_at_5 == 1.0
    assert result.mean_reciprocal_rank == 1.0


def test_msrvtt_annotations_load_positive_caption_and_absolute_video_path(tmp_path, monkeypatch):
    videos = tmp_path / "videos"
    videos.mkdir()
    video = videos / "video_001.mp4"
    video.touch()
    path = tmp_path / "dataset" / "annotations.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"samples": [{
        "id": "video_001", "video": "../videos/video_001.mp4", "duration_seconds": 18.0,
        "captions": {"positive": ["correct caption"], "negative": ["wrong caption"]},
    }]}))
    monkeypatch.chdir(tmp_path)
    sample = load_annotations(Path("dataset/annotations.json"))[0]
    assert sample.video_path == video
    assert sample.video_path.is_absolute()
    assert sample.caption == "correct caption"


def test_mismatched_embedding_dimensions_are_reported(tmp_path):
    class BadText(TextEmbeddingExtractor):
        def encode_texts(self, texts):
            return np.ones((len(texts), 3), dtype=np.float32)
    path = tmp_path / "a.mp4"
    path.touch()
    sample = VideoSample("a", path, "caption", 15)
    with pytest.raises(ValueError, match="dimensions differ"):
        evaluate([sample], EmbeddingBackend("bad", FixedVideo(), BadText()))
