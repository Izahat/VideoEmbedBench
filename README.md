# VideoEmbedBench

Benchmark video-text and audio-text retrieval with Qwen3-VL-Embedding-2B, BidirLM-Omni-2.5B-Embedding, and an R3D-18 + SentenceTransformer baseline. Downloaded models, media, and results stay in local folders and are excluded from Git.

## What gets prepared

- `dataset/msrvtt_100/`: 100 MSR-VTT `test_1k` clips, filtered to 15–30 seconds.
- `dataset/msrvtt_19/`: a 19-clip subset that reuses files from `msrvtt_100`.
- `dataset/audio_100/`: 100 Clotho audio clips with five captions each.
- `models/Qwen3-VL-Embedding-2B/`, `models/BidirLM-Omni-2.5B-Embedding/`, and `models/Cosmos-Embed1-448p-anomaly-detection/`: local Hugging Face model snapshots.
- `results/`: benchmark JSON files, separated by dataset.

Model pages: [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B), [BidirLM-Omni-2.5B-Embedding](https://huggingface.co/BidirLM/BidirLM-Omni-2.5B-Embedding), and [Cosmos-Embed1-448p-anomaly-detection](https://huggingface.co/nvidia/Cosmos-Embed1-448p-anomaly-detection).

The MSR-VTT captions form the retrieval queries. The benchmark reports Recall@1, Recall@5, and MRR. The 19-video set is a quick local subset; the 100-video set is the larger comparison set. The full 10,000-video corpus workflow is not included.

## Benchmark results: MSR-VTT (100 videos)

To evaluate the original [Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B), download it with `python scripts/download_models.py --model qwen8b`, then run:

```bash
python scripts/benchmark.py compare --dataset dataset/msrvtt_100/annotations.json --backend qwen8b --device cuda --output results/qwen8b_msrvtt_100.json
```

The original checkpoint is loaded in FP16 with layers spread across GPU, CPU and, when necessary, disk. Video preprocessing and CPU/disk offloading require extra memory and can make inference slow.

To evaluate [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) on the same dataset, download it with `python scripts/download_models.py --model embeddinggemma2`, then run:

```bash
python scripts/benchmark.py compare --dataset dataset/msrvtt_100/annotations.json --backend embeddinggemma2 --device cuda --output results/embeddinggemma2_msrvtt_100.json
```

It uses BF16 on supported GPUs, FP32 otherwise, and the SearchQuery text prompt.

| Rank | Model | Recall@1 | Recall@5 | MRR |
| ---: | --- | ---: | ---: | ---: |
| 1 | Qwen3-VL-Embedding-8B (FP16) | 83% | 97% | 0.885 |
| 2 | EmbeddingGemma 2 | 81% | 93% | 0.869 |
| 3 | Qwen3-VL-Embedding-2B | 76% | 94% | 0.843 |
| 4 | Cosmos-Embed1-448p-anomaly-detection (FP16) | 75% | 92% | 0.828 |
| 5 | BidirLM Native (timestamps) | 71% | 91% | 0.800 |
| 6 | BidirLM Sampled Frames | 67% | 88% | 0.771 |
| 7 | R3D-18 + SentenceTransformer | 13% | 40% | 0.244 |

**Winner:** Qwen3-VL-Embedding-8B. This run used 100 MSR-VTT videos, each 15–30 seconds long.

## Run everything with Docker

Install Docker Engine with the Docker Compose plugin. From the project root, run:

```bash
cp .env.example .env
```

On Linux, set `HOST_UID` and `HOST_GID` in `.env` to the numbers printed by `id -u` and `id -g`. Then start the stack:

```bash
docker compose -f docker/compose.yaml up --build
```

Compose runs three stages in order and prints download progress in the terminal: it downloads both models into `models/`, prepares the 100-clip MSR-VTT dataset and derives the 19-clip subset, then downloads and prepares 100 Clotho audio clips. Once setup finishes, Streamlit starts and the logs show **http://localhost:8501**. Open that link, select a dataset and its compatible model, then click **Run evaluation**.

The image installs Python dependencies with [uv](https://docs.astral.sh/uv/) and keeps its package download cache between builds; Docker also reuses the dependency layer while `requirements.txt` stays unchanged.

The first startup downloads model weights and media, so it can take a while. Later starts reuse completed files. Use `docker compose -f docker/compose.yaml logs -f app` to view the app logs in another terminal, and `Ctrl+C` to stop the stack.

For NVIDIA GPU inference, install the NVIDIA Container Toolkit and run:

```bash
docker compose -f docker/compose.yaml -f docker/compose.gpu.yaml up --build
```

The default Compose setup can run on CPU, but large embedding models will be slower. Model and dataset files are bind-mounted to the project folders, so they remain available after containers stop.

## Run without Docker

Install Python 3.12 and [uv](https://docs.astral.sh/uv/), then create an environment and install dependencies:

```bash
uv venv venv --python 3.12
```

Activate it in Bash:

```bash
source venv/bin/activate
```

Or activate it in Fish:

```fish
source venv/bin/activate.fish
```

Then install the Python dependencies:

```bash
uv pip install -r requirements.txt
```

Download model weights into `models/`. Hugging Face shows per-file transfer progress and resumes interrupted downloads:

```bash
python scripts/download_models.py
```

To download only one model, use `--model qwen`, `--model bidirlm`, or `--model cosmos`. To refresh a local model snapshot, add `--force`.

Prepare all three datasets (MSR-VTT 100, its 19-clip subset, and Clotho audio 100):

```bash
python scripts/prepare_all.py
```

The script skips complete datasets. Add `--force` to re-prepare them. You can also run an individual preparation script: `scripts/prepare_100_msrvtt.py`, `scripts/prepare_msrvtt_subset.py`, or `scripts/prepare_100.py`.

Start the interface:

```bash
python scripts/run_streamlit.py
```

Open <http://localhost:8501>. Select **MSR-VTT 19-video subset**, **MSR-VTT test 100 videos**, or **Clotho audio test (100 clips)**. Video datasets offer Qwen, Cosmos Embed1, both BidirLM video modes, and R3D-18 + SentenceTransformer. Cosmos uses eight 448×448 frames and loads its weights in FP16 on CUDA. The audio dataset offers BidirLM audio ↔ text. Results are saved under `results/msrvtt_19/`, `results/msrvtt_100/`, and `results/audio_100/`.

## Run a benchmark from the terminal

For example, compare the video backends on the 100-clip dataset:

```bash
python scripts/benchmark.py compare \
  --dataset dataset/msrvtt_100/annotations.json \
  --backend all
```

Run Cosmos alone on the same 100-video MSR-VTT set with CUDA/FP16:

```bash
python scripts/benchmark.py compare \
  --dataset dataset/msrvtt_100/annotations.json \
  --backend cosmos \
  --device cuda \
  --output results/cosmos_msrvtt_100.json
```

The `all` comparison also includes Cosmos. This anomaly-focused checkpoint is being evaluated here on general MSR-VTT videos, so treat its score as a cross-domain comparison.

For audio:

```bash
python scripts/benchmark_audio.py --dataset dataset/audio_100/annotations.json
```

## Data and licenses

MSR-VTT is fetched from [VLM2Vec/MSR-VTT](https://huggingface.co/datasets/VLM2Vec/MSR-VTT). The optional audio benchmark uses [Clotho](https://huggingface.co/datasets/gijs/clotho), with audio from Freesound and captions governed by the [Clotho terms](https://zenodo.org/records/4783391). Check the source dataset terms before redistributing downloaded files. Do not commit model weights, media, or benchmark results to Git.
