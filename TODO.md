# TODO / implementation status

- [x] Create `.env.example`, local `.env`, `requirements.txt`, and `.gitignore`.
- [x] Ignore `help_files/` and `models/` so vendored references and model weights stay local.
- [x] Add abstract video and text embedding extractor contracts.
- [x] Add a Qwen3-VL backend using the upstream embedding implementation already present in `help_files/`.
- [x] Add a temporal R3D-18 + SentenceTransformer baseline with a shared Kinetics label space.
- [x] Add a reproducible set of 20 synthetic 15-second video/caption pairs and JSONL manifest generation.
- [x] Add Rich CLI summaries, JSON output, a Typer CLI, and pytest configuration/unit tests.
- [x] Add a Streamlit UI for model/dataset settings, sample previews, metrics, similarity matrix, and result download.
- [x] Download Qwen3-VL-Embedding-2B weights into `models/` (about 4.26 GB; verified as a full Safetensors file).
- [x] Run core unit tests (`3 passed`) and verify the Typer CLI help.
- [ ] Run both model backends on a GPU and compare their behavior on real licensed footage.
- [ ] Replace or supplement synthetic smoke-test clips with a documented, licensed real-video evaluation set.
- [ ] Add batch-size and caching controls for larger evaluation corpora.

## Design notes

The Qwen model card describes a multimodal embedding model supporting video and text inputs in one representation space, 2B parameters, up to 2048 output dimensions, and a 32K context. This makes it a direct fit for paired text-video retrieval. Its published dependencies include recent Transformers, qwen-vl-utils, and PyTorch. The code in `help_files/Qwen3-VL-Embedding` is used as the local helper implementation; the actual checkpoint is kept separately in `models/`.

R3D-18 and a generic sentence encoder do not naturally share a vector space. To keep the baseline meaningful, the R3D classifier emits Kinetics-400 logits while text is mapped to similarities against the same 400 label descriptions. This baseline is class-label mediated and should not be interpreted as an aligned dense embedding model.

The dataset generator makes short synthetic motion clips with visible titles. This permits reliable smoke testing without downloading third-party video, but it does not measure general video-text retrieval quality.
