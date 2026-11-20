# TODO / implementation status

- [x] Create `.env.example`, local `.env`, `requirements.txt`, and `.gitignore`.
- [x] Ignore `help_files/` and `models/` so vendored references and model weights stay local.
- [x] Add abstract video and text embedding extractor contracts.
- [x] Add a Qwen3-VL backend using the upstream embedding implementation already present in `help_files/`.
- [x] Add a temporal R3D-18 + SentenceTransformer baseline with a shared Kinetics label space.
- [x] Add a 100-video MSR-VTT `test_1k` downloader filtered to 15–30 second clips.
- [x] Save both backend comparisons together with Recall@1, Recall@5, and MRR in `results/comparison.json`.
- [x] Add Rich CLI summaries, JSON output, a Typer CLI, and pytest configuration/unit tests.
- [x] Add a Streamlit UI for the 100-video MSR-VTT set, model comparison, bounded previews, metrics, and result downloads.
- [x] Download Qwen3-VL-Embedding-2B weights into `models/` (about 4.26 GB; verified as a full Safetensors file).
- [x] Run core unit tests (`3 passed`) and verify the Typer CLI help.
- [ ] Run both model backends on a GPU and compare their behavior on real licensed footage.
- [ ] Run both model backends on a GPU and inspect their retrieval results.
- [x] Bound R3D video processing to one clip at a time and omit full similarity matrices above 1,000 videos.
- [x] Add a Clotho 100-clip audio-text dataset preparation script, BidirLM audio embeddings, retrieval metrics, CLI, and Streamlit mode.

## Design notes

The Qwen model card describes a multimodal embedding model supporting video and text inputs in one representation space, 2B parameters, up to 2048 output dimensions, and a 32K context. This makes it a direct fit for paired text-video retrieval. Its published dependencies include recent Transformers, qwen-vl-utils, and PyTorch. The code in `help_files/Qwen3-VL-Embedding` is used as the local helper implementation; the actual checkpoint is kept separately in `models/`.

R3D-18 and a generic sentence encoder do not naturally share a vector space. To keep the baseline meaningful, the R3D classifier emits Kinetics-400 logits while text is mapped to similarities against the same 400 label descriptions. This baseline is class-label mediated and should not be interpreted as an aligned dense embedding model.

The benchmark uses exactly 100 clips from the MSR-VTT `test_1k` split, filtered to 15–30 seconds and excluding source video `video7592`. It stores one positive caption per clip and five sampled negatives. The full-corpus downloader and its app option were removed.
