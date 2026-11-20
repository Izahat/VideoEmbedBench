# VideoEmbedBench

An extensible benchmark scaffold for text-to-video retrieval. It includes two interchangeable paired embedding backends:

- **Qwen3-VL-Embedding-2B** — one multimodal encoder produces text and video embeddings in the same vector space. Video is sampled into frames by the upstream Qwen implementation.
- **R3D-18 + SentenceTransformer** — a temporal 3D CNN produces Kinetics-400 class scores for a clip; a text encoder maps captions to similarities against the same class labels. This is a lightweight, label-space baseline and is not trained on this dataset.

The included dataset contains 20 generated 15-second clips. It is reproducible and useful for checking installation, video decoding, inference, and retrieval reporting. It is **synthetic**, so scores do not represent real-world video understanding. Replace it with a licensed domain dataset for meaningful model comparisons.

## Setup

Python 3.11–3.13 and `ffmpeg` are recommended. The Qwen model card specifies `transformers>=4.57.0`, `qwen-vl-utils>=0.0.14`, and PyTorch 2.8. The optional R3D baseline also needs TorchVision, OpenCV, and Sentence Transformers.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python scripts/generate_dataset.py
python scripts/benchmark.py download-model
```

The model snapshot is stored under `models/Qwen3-VL-Embedding-2B/`. Model files, generated videos, and the local `.env` are excluded from Git. For CPU-only machines, install the CPU build of PyTorch appropriate to your platform before the remaining requirements. A 2B-parameter model is compute and memory intensive; no GPU was available in the development environment used to prepare this scaffold.

## Run a benchmark

```bash
python scripts/benchmark.py evaluate-dataset --backend qwen
python scripts/benchmark.py evaluate-dataset --backend r3d --device cpu
```

The CLI prints a Rich summary and saves the full similarity matrix and metrics as JSON in `results/`.

## Streamlit interface

```bash
streamlit run app.py
```

The app exposes dataset, backend, device, frame count, sample previews, retrieval metrics, the similarity matrix, and a downloadable JSON result.

## Dataset format

`data/manifest.jsonl` has one JSON object per row:

```json
{"id":"sample-01","video_path":"data/videos/sample_01.mp4","caption":"A person walks across a room.","duration_seconds":15}
```

Paths are resolved relative to the project root. The evaluation reports diagonal text-to-video Top-1 accuracy and mean reciprocal rank; each caption is matched to the video on the same row.

## Add a model

Implement `VideoEmbeddingExtractor.encode_videos(paths)` and `TextEmbeddingExtractor.encode_texts(texts)` under `src/video_embed_bench/models/`, then return an `EmbeddingBackend` that pairs the two encoders. Both must output two-dimensional arrays with the same embedding dimension and a shared semantic space. The evaluator checks input counts and dimensions before ranking.

## Tests

The unit tests use tiny deterministic fake encoders and do not download models:

```bash
pytest
```

## Work notes

See [TODO.md](TODO.md) for the requested task checklist and implementation notes.
