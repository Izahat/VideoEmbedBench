# VideoEmbedBench

An extensible benchmark scaffold for text-to-video retrieval. `scripts/prepare_msrvtt.py` downloads 19 15–30 second clips from the Hugging Face MSR-VTT test split, stores them in `dataset/videos/`, and writes `dataset/annotations.json` with one positive and five negative captions per video. Negative captions are sampled from other selected videos. Dataset content stays local and is excluded from Git.

The benchmark includes three interchangeable paired embedding backends:

- **Qwen3-VL-Embedding-2B** — one multimodal encoder produces text and video embeddings in the same vector space. Video is sampled into frames by the upstream Qwen implementation.
- **R3D-18 + SentenceTransformer** — a temporal 3D CNN produces Kinetics-400 class scores for a clip; a text encoder maps captions to similarities against the same class labels. This is a lightweight, label-space baseline and is not trained on this dataset.
- **BidirLM-Omni-2.5B-Embedding** — available in two modes: native video input, where the processor inserts frame timestamps into the ordered visual token sequence, and an image baseline that averages independently encoded frames.

The synthetic smoke-test generator remains available as `scripts/generate_dataset.py`; MSR-VTT is the default evaluation dataset.

## Setup

Python 3.11–3.13 and `ffmpeg` are recommended. The Qwen model card specifies `transformers>=4.57.0`, `qwen-vl-utils>=0.0.14`, and PyTorch 2.8. The Qwen utility uses Decord for video decoding to avoid a known TorchVision/PyAV API mismatch. The optional R3D baseline also needs TorchVision, OpenCV, and Sentence Transformers.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python scripts/prepare_msrvtt.py
python scripts/benchmark.py download-model
python scripts/benchmark.py download-model --model-id BidirLM/BidirLM-Omni-2.5B-Embedding --destination models/BidirLM-Omni-2.5B-Embedding
```

Model snapshots are stored under `models/`. Model files, generated videos, and the local `.env` are excluded from Git. For CPU-only machines, install the CPU build of PyTorch appropriate to your platform before the remaining requirements. These multi-billion-parameter models are compute and memory intensive; no GPU was available in the development environment used to prepare this scaffold.

## Run a benchmark

```bash
python scripts/benchmark.py compare --backend all
python scripts/benchmark.py compare --backend bidirlm-native --max-frames 16
python scripts/benchmark.py compare --backend bidirlm-frames --max-frames 16
python scripts/benchmark.py compare --backend bidirlm-both --max-frames 8
```

Both BidirLM runs save their metrics and similarity matrices under `results/` like the other backends. Native mode uses the model's video processor and timestamps; frame-mean mode encodes sampled frames independently and averages them. Use `--backend bidirlm-both` to compare only these modes, or `--backend all` to include Qwen and R3D.

The CLI prints Rich summaries and saves each selected model's Recall@1, Recall@5, and MRR together in `results/comparison.json`.

## Streamlit interface

```bash
streamlit run app.py
```

The app exposes dataset, backend, device, frame count, sample previews, retrieval metrics, the similarity matrix, and a downloadable JSON result.

## Dataset format

`dataset/annotations.json` stores one object per video:

```json
{"id":"video_001","video":"videos/video_001.mp4","duration_seconds":18.2,"captions":{"positive":["A person walks across a room."],"negative":["A dog catches a ball."]}}
```

Video paths are resolved relative to `annotations.json`. Evaluation ranks all 19 videos for each positive caption and reports Recall@1, Recall@5, and MRR; the other videos supply the retrieval negatives.

## Add a model

Implement `VideoEmbeddingExtractor.encode_videos(paths)` and `TextEmbeddingExtractor.encode_texts(texts)` under `src/video_embed_bench/models/`, then return an `EmbeddingBackend` that pairs the two encoders. Both must output two-dimensional arrays with the same embedding dimension and a shared semantic space. The evaluator checks input counts and dimensions before ranking.

## Tests

The unit tests use tiny deterministic fake encoders and do not download models:

```bash
pytest
```

## Work notes

See [TODO.md](TODO.md) for the requested task checklist and implementation notes.
