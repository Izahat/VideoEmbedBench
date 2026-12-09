from pathlib import Path
import os
import sys

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from video_embed_bench.dataset import load_dataset


def release_model_memory():
    import gc
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_model_reference(value: str) -> str | Path:
    """Accept either a local checkpoint path or a Hugging Face model ID."""
    path = Path(value)
    if path.is_absolute():
        return path
    rooted = ROOT / path
    if value.startswith(("models/", "./", "../")) or rooted.exists():
        return rooted
    return value


st.set_page_config(page_title="Video Embed Bench", page_icon="🎬", layout="wide")
st.title("🎬 Video Embedding Bench")
st.caption("Evaluate video-text and audio-text embeddings on the selected dataset.")

with st.sidebar:
    st.header("Run settings")
    dataset_options = [
        "MSR-VTT 19-video subset",
        "MSR-VTT test 100 videos",
        "Clotho audio test (100 clips)",
    ]
    dataset_default = {"msrvtt_19": 0, "msrvtt_100": 1, "audio_100": 2}.get(
        os.getenv("DATASET_CHOICE", "").lower(), 0
    )
    dataset_choice = st.radio("Dataset", dataset_options, index=dataset_default)
    default_manifest = {
        "MSR-VTT 19-video subset": "dataset/msrvtt_19/annotations.json",
        "MSR-VTT test 100 videos": "dataset/msrvtt_100/annotations.json",
        "Clotho audio test (100 clips)": "dataset/audio_100/annotations.json",
    }[dataset_choice]
    manifest_path = st.text_input("Dataset annotations", default_manifest, key=f"manifest-{dataset_choice}")
    is_audio_choice = dataset_choice == "Clotho audio test (100 clips)"
    backend_options = ["BidirLM audio ↔ text"] if is_audio_choice else [
        "Qwen3-VL-Embedding-2B",
        "Qwen3-VL-Embedding-8B (FP16 CPU/GPU offload)",
        "Cosmos-Embed1-448p-anomaly-detection (FP16 on GPU)",
        "EmbeddingGemma 2",
        "BidirLM native video (timestamps)",
        "BidirLM sampled-frame mean",
        "R3D-18 + SentenceTransformer",
    ]
    backend_name = st.radio(
        "Модель для проверки",
        backend_options,
        index=0,
        help="Выбери модель и нажми Run evaluation. Результаты сохраняются отдельно для каждого backend.",
    )
    device = st.selectbox("Device", ["auto", "cpu", "cuda"], index=["auto", "cpu", "cuda"].index(os.getenv("DEVICE", "auto")))
    max_frames = st.slider("Frames per video", 1, 64, int(os.getenv("MAX_FRAMES", "16")))
    if backend_name.startswith("Qwen3-VL-Embedding-8B"):
        qwen8b_model_path = st.text_input("Qwen 8B model path", "models/Qwen3-VL-Embedding-8B")
    elif backend_name.startswith("Qwen"):
        model_path = st.text_input("Qwen: local path or Hugging Face ID", os.getenv("MODEL_PATH", "models/Qwen3-VL-Embedding-2B"))
    elif backend_name.startswith("Cosmos"):
        cosmos_model_path = st.text_input("Cosmos: local path or Hugging Face ID", os.getenv("COSMOS_MODEL_PATH", "models/Cosmos-Embed1-448p-anomaly-detection"))
        st.caption("Cosmos uses eight 448×448 frames per video and FP16 weights on CUDA.")
    elif backend_name == "EmbeddingGemma 2":
        embeddinggemma2_model_path = st.text_input("EmbeddingGemma 2: local path or Hugging Face ID", os.getenv("EMBEDDINGGEMMA2_MODEL_PATH", "models/embeddinggemma-2"))
        st.caption("EmbeddingGemma 2 uses BF16 on supported GPUs and FP32 otherwise.")
    if backend_name == "BidirLM audio ↔ text":
        bidirlm_model_path = st.text_input("BidirLM audio model: local path or Hugging Face ID", os.getenv("BIDIRLM_MODEL_PATH", "BidirLM/BidirLM-Omni-2.5B-Embedding"))
    elif backend_name.startswith("BidirLM"):
        bidirlm_model_path = st.text_input("BidirLM: local path or Hugging Face ID", os.getenv("BIDIRLM_MODEL_PATH", "models/BidirLM-Omni-2.5B-Embedding"))
        if "native video" in backend_name:
            st.caption("BidirLM обрабатывает видео как последовательность кадров с временными метками.")
        else:
            st.caption("Отдельно кодирует кадры как изображения и усредняет их embeddings.")
    run = st.button("Run evaluation", type="primary", use_container_width=True)

manifest = Path(manifest_path)
if not manifest.is_absolute():
    manifest = ROOT / manifest

audio_samples = []
samples = []
is_audio_dataset = dataset_choice == "Clotho audio test (100 clips)"
result_dir = ROOT / "results" / {
    "MSR-VTT 19-video subset": "msrvtt_19",
    "MSR-VTT test 100 videos": "msrvtt_100",
    "Clotho audio test (100 clips)": "audio_100",
}[dataset_choice]
if manifest.exists():
    if is_audio_dataset:
        from video_embed_bench.dataset import load_audio_annotations
        audio_samples = load_audio_annotations(manifest)
        c1, c2 = st.columns(2)
        c1.metric("Audio clips", len(audio_samples))
        c2.metric("Caption queries", sum(len(sample.captions) for sample in audio_samples))
        with st.expander("Audio dataset preview", expanded=False):
            for sample in audio_samples[:10]:
                st.markdown(f"**{sample.sample_id}** · {sample.duration_seconds:g}s")
                st.audio(str(sample.audio_path))
                for caption in sample.captions:
                    st.write(f"• {caption}")
    else:
        samples = load_dataset(manifest)
    c1, c2, c3 = st.columns(3)
    if not is_audio_dataset:
        c1.metric("Samples", len(samples))
        c2.metric("Clip duration", f"{min(s.duration_seconds for s in samples):g}–{max(s.duration_seconds for s in samples):g}s" if samples else "—")
        c3.metric("Videos found", f"{sum(s.video_path.is_file() for s in samples)}/{len(samples)}")
        with st.expander("Dataset preview", expanded=False):
            preview_samples = samples[:20]
            st.caption(f"Showing {len(preview_samples)} of {len(samples)} samples. Evaluation uses the full selected dataset.")
            for sample in preview_samples:
                left, right = st.columns([1, 2])
                with left:
                    if sample.video_path.is_file():
                        st.video(str(sample.video_path))
                    else:
                        st.warning(f"Missing: {sample.video_path}")
                with right:
                    st.markdown(f"**{sample.sample_id}** · {sample.duration_seconds:g}s")
                    st.write(sample.caption)
else:
    if is_audio_dataset:
        st.info("Audio dataset not found. Run `python scripts/prepare_100.py` to download 100 Clotho test clips with captions.")
    elif dataset_choice == "MSR-VTT 19-video subset":
        st.info("19-video dataset not found. Run `python scripts/prepare_100_msrvtt.py --count 19 --output dataset/msrvtt_19` to prepare it.")
    else:
        st.info("MSR-VTT 100 dataset not found. Run `python scripts/prepare_100_msrvtt.py` to download the 100 test clips and captions.")
    samples = []

if run and backend_name == "BidirLM audio ↔ text":
    if not audio_samples:
        st.error("Select Clotho audio test and run `python scripts/prepare_100.py` before evaluation.")
    else:
        try:
            with st.spinner("Loading BidirLM audio encoder and evaluating captions…"):
                from video_embed_bench.evaluation import evaluate_audio, save_audio_result
                from video_embed_bench.models.bidirlm import create_bidirlm_audio_backend
                audio_backend = create_bidirlm_audio_backend(
                    resolve_model_reference(bidirlm_model_path), device
                )
                audio_result = evaluate_audio(audio_samples, audio_backend)
                output_path = save_audio_result(audio_result, result_dir)
                del audio_backend
                release_model_memory()
            st.success(f"Audio evaluation complete. Results saved to `{output_path.relative_to(ROOT)}`")
            a, b, c = st.columns(3)
            a.metric("Recall@1", f"{audio_result.top1_accuracy:.1%}")
            b.metric("Recall@5", f"{audio_result.recall_at_5:.1%}")
            c.metric("MRR", f"{audio_result.mean_reciprocal_rank:.3f}")
            st.caption(f"{audio_result.sample_count} audio clips · {audio_result.query_count} caption queries · any of an audio clip's five captions is a valid match.")
            st.download_button("Download audio results", output_path.read_bytes(), file_name=output_path.name, mime="application/json")
        except Exception as exc:
            message = str(exc)
            exc.__traceback__ = None
            del exc
            try:
                del audio_backend
            except UnboundLocalError:
                pass
            release_model_memory()
            st.error(f"Audio evaluation failed: {message}")
elif run:
    if not samples:
        st.error("Choose a manifest containing at least one sample.")
    else:
        try:
            with st.spinner("Loading model and computing embeddings…"):
                from video_embed_bench.evaluation import evaluate, save_result

                if backend_name.startswith("Qwen3-VL-Embedding-8B"):
                    from video_embed_bench.models.qwen8b import create_qwen8b_backend
                    backend = create_qwen8b_backend(resolve_model_reference(qwen8b_model_path), device)
                elif backend_name.startswith("Qwen"):
                    from video_embed_bench.models.qwen import create_qwen_backend
                    backend = create_qwen_backend(resolve_model_reference(model_path), max_frames)
                elif backend_name.startswith("Cosmos"):
                    from video_embed_bench.models.cosmos import create_cosmos_backend
                    backend = create_cosmos_backend(resolve_model_reference(cosmos_model_path), device)
                elif backend_name == "EmbeddingGemma 2":
                    from video_embed_bench.models.embeddinggemma2 import create_embeddinggemma2_backend
                    backend = create_embeddinggemma2_backend(resolve_model_reference(embeddinggemma2_model_path), device)
                elif backend_name.startswith("BidirLM"):
                    from video_embed_bench.models.bidirlm import create_bidirlm_backend
                    mode = "frame-mean" if "frame mean" in backend_name else "native"
                    backend = create_bidirlm_backend(resolve_model_reference(bidirlm_model_path), max_frames, device, mode)
                else:
                    from video_embed_bench.models.r3d import create_r3d_backend
                    backend = create_r3d_backend(device, max_frames)
                result = evaluate(samples, backend)
                output_path = save_result(result, result_dir)
                del backend
                release_model_memory()

            st.success(f"Evaluation complete. Detailed output: `{output_path.relative_to(ROOT)}`")
            a, b, c = st.columns(3)
            a.metric("Recall@1", f"{result.top1_accuracy:.1%}")
            b.metric("Recall@5", f"{result.recall_at_5:.1%}")
            c.metric("Mean reciprocal rank", f"{result.mean_reciprocal_rank:.3f}")
            with st.expander(f"{result.backend} · similarity matrix", expanded=True):
                if result.similarities is None:
                    st.info("Similarity matrices are omitted for datasets over 1,000 videos; retrieval metrics still use the full dataset.")
                else:
                    st.caption("Each row is a caption; columns are videos in manifest order.")
                    matrix = {"Caption": result.captions}
                    matrix.update({
                        f"{sample.sample_id} · {sample.caption[:25]}": [result.similarities[i][j] for i in range(len(samples))]
                        for j, sample in enumerate(samples)
                    })
                    st.dataframe(matrix, use_container_width=True)
                st.download_button(
                    f"Download {output_path.name}",
                    output_path.read_bytes(),
                    file_name=output_path.name,
                    mime="application/json",
                    key=f"download-{output_path.name}",
                )
        except Exception as exc:
            # Do not render/store the traceback: its constructor frames can
            # retain a partially loaded multi-billion-parameter model after
            # CUDA OOM and prevent the next Streamlit run from recovering.
            message = str(exc)
            exc.__traceback__ = None
            del exc
            try:
                del backend
            except UnboundLocalError:
                pass
            release_model_memory()
            st.error(f"Evaluation failed: {message}")
            if "out of memory" in message.lower():
                st.info("Close other GPU workloads and retry. Lower Frames per video if inference still runs out of memory.")
                if backend_name.startswith("BidirLM"):
                    st.info("BidirLM now loads in BF16/FP16 on CUDA to reduce the model's memory use. Restart Streamlit once to clear memory left by this failed load.")

st.divider()
st.caption("Each query is matched against all clips in the selected video or audio dataset; other clips provide negatives.")
