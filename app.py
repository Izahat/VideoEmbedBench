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


st.set_page_config(page_title="Video Embed Bench", page_icon="🎬", layout="wide")
st.title("🎬 Video Embedding Bench")
st.caption("Compare video and text embeddings on a small paired retrieval dataset.")

with st.sidebar:
    st.header("Run settings")
    backend_name = st.radio(
        "Модель для проверки",
        ["Qwen3-VL-Embedding-2B", "BidirLM native video (timestamps)", "BidirLM sampled-frame mean", "Compare both BidirLM modes", "R3D-18 + SentenceTransformer"],
        help="Выбери модель и нажми Run evaluation. Результаты сохраняются отдельно для каждого backend.",
    )
    manifest_path = st.text_input("Dataset annotations", os.getenv("DATASET_PATH", "dataset/annotations.json"))
    device = st.selectbox("Device", ["auto", "cpu", "cuda"], index=["auto", "cpu", "cuda"].index(os.getenv("DEVICE", "auto")))
    max_frames = st.slider("Frames per video", 1, 64, int(os.getenv("MAX_FRAMES", "16")))
    if backend_name.startswith("Qwen"):
        model_path = st.text_input("Путь к Qwen", os.getenv("MODEL_PATH", "models/Qwen3-VL-Embedding-2B"))
    elif backend_name.startswith("BidirLM") or backend_name == "Compare both BidirLM modes":
        bidirlm_model_path = st.text_input("Путь к BidirLM", os.getenv("BIDIRLM_MODEL_PATH", "models/BidirLM-Omni-2.5B-Embedding"))
        if backend_name == "Compare both BidirLM modes":
            st.caption("Запустит native video с временными метками и усреднение кадров на одном наборе видео.")
        elif "native video" in backend_name:
            st.caption("BidirLM обрабатывает видео как последовательность кадров с временными метками.")
        else:
            st.caption("Отдельно кодирует кадры как изображения и усредняет их embeddings.")
    run = st.button("Run evaluation", type="primary", use_container_width=True)

manifest = Path(manifest_path)
if not manifest.is_absolute():
    manifest = ROOT / manifest

if manifest.exists():
    samples = load_dataset(manifest)
    c1, c2, c3 = st.columns(3)
    c1.metric("Samples", len(samples))
    c2.metric("Clip duration", f"{min(s.duration_seconds for s in samples):g}–{max(s.duration_seconds for s in samples):g}s" if samples else "—")
    c3.metric("Videos found", f"{sum(s.video_path.is_file() for s in samples)}/{len(samples)}")
    with st.expander("Dataset samples", expanded=False):
        for sample in samples:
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
    st.info("Dataset not found. Run `python scripts/prepare_msrvtt.py` to download the 19 MSR-VTT clips.")
    samples = []

if run:
    if not samples:
        st.error("Choose a manifest containing at least one sample.")
    else:
        try:
            with st.spinner("Loading model and computing embeddings…"):
                from video_embed_bench.evaluation import evaluate, save_result

                if backend_name == "Compare both BidirLM modes":
                    from video_embed_bench.models.bidirlm import create_bidirlm_backend

                    comparisons = []
                    for mode in ("native", "frame-mean"):
                        backend = create_bidirlm_backend(ROOT / bidirlm_model_path, max_frames, device, mode)
                        result = evaluate(samples, backend)
                        output_path = save_result(result, ROOT / "results")
                        comparisons.append((result, output_path))
                        del backend
                        release_model_memory()
                else:
                    if backend_name.startswith("Qwen"):
                        from video_embed_bench.models.qwen import create_qwen_backend
                        backend = create_qwen_backend(ROOT / model_path, max_frames)
                    elif backend_name.startswith("BidirLM"):
                        from video_embed_bench.models.bidirlm import create_bidirlm_backend
                        mode = "frame-mean" if "frame mean" in backend_name else "native"
                        backend = create_bidirlm_backend(ROOT / bidirlm_model_path, max_frames, device, mode)
                    else:
                        from video_embed_bench.models.r3d import create_r3d_backend
                        backend = create_r3d_backend(device, max_frames)
                    result = evaluate(samples, backend)
                    output_path = save_result(result, ROOT / "results")
                    comparisons = [(result, output_path)]
                    del backend
                    release_model_memory()

            if backend_name == "Compare both BidirLM modes":
                st.success("Both BidirLM modes finished. Results were saved separately.")
                st.dataframe(
                    [
                        {
                            "Model": result.backend,
                            "Samples": result.sample_count,
                            "Recall@1": f"{result.top1_accuracy:.1%}",
                            "Recall@5": f"{result.recall_at_5:.1%}",
                            "MRR": f"{result.mean_reciprocal_rank:.3f}",
                            "Result file": str(path.relative_to(ROOT)),
                        }
                        for result, path in comparisons
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            for result, output_path in comparisons:
                if backend_name != "Compare both BidirLM modes":
                    st.success(f"Evaluation complete. Detailed output: `{output_path.relative_to(ROOT)}`")
                    a, b, c = st.columns(3)
                    a.metric("Recall@1", f"{result.top1_accuracy:.1%}")
                    b.metric("Recall@5", f"{result.recall_at_5:.1%}")
                    c.metric("Mean reciprocal rank", f"{result.mean_reciprocal_rank:.3f}")
                with st.expander(f"{result.backend} · similarity matrix", expanded=backend_name != "Compare both BidirLM modes"):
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
                if backend_name.startswith("BidirLM") or backend_name == "Compare both BidirLM modes":
                    st.info("BidirLM now loads in BF16/FP16 on CUDA to reduce the model's memory use. Restart Streamlit once to clear memory left by this failed load.")

st.divider()
st.caption("MSR-VTT test subset; negative captions are other clips' positive captions.")
