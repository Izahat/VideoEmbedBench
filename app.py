from pathlib import Path
import os
import sys

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from video_embed_bench.dataset import load_dataset

st.set_page_config(page_title="Video Embed Bench", page_icon="🎬", layout="wide")
st.title("🎬 Video Embedding Bench")
st.caption("Compare video and text embeddings on a small paired retrieval dataset.")

with st.sidebar:
    st.header("Run settings")
    backend_name = st.selectbox("Backend", ["Qwen3-VL-Embedding-2B", "R3D-18 + SentenceTransformer"])
    manifest_path = st.text_input("Dataset annotations", os.getenv("DATASET_PATH", "dataset/annotations.json"))
    device = st.selectbox("Device", ["auto", "cpu", "cuda"], index=["auto", "cpu", "cuda"].index(os.getenv("DEVICE", "auto")))
    max_frames = st.slider("Frames per video", 1, 64, int(os.getenv("MAX_FRAMES", "16")))
    model_path = st.text_input("Qwen model path", os.getenv("MODEL_PATH", "models/Qwen3-VL-Embedding-2B"))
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
    st.info("Dataset not found. Run `python scripts/prepare_msrvtt.py` to download the 20 MSR-VTT clips.")
    samples = []

if run:
    if not samples:
        st.error("Choose a manifest containing at least one sample.")
    else:
        try:
            with st.spinner("Loading model and computing embeddings…"):
                if backend_name.startswith("Qwen"):
                    from video_embed_bench.models.qwen import create_qwen_backend
                    backend = create_qwen_backend(ROOT / model_path, max_frames)
                else:
                    from video_embed_bench.models.r3d import create_r3d_backend
                    backend = create_r3d_backend(device, max_frames)
                from video_embed_bench.evaluation import evaluate, save_result
                result = evaluate(samples, backend)
                output_path = save_result(result, ROOT / "results")
            st.success(f"Evaluation complete. Detailed output: `{output_path.relative_to(ROOT)}`")
            a, b = st.columns(2)
            a.metric("Top-1 retrieval accuracy", f"{result.top1_accuracy:.1%}")
            b.metric("Mean reciprocal rank", f"{result.mean_reciprocal_rank:.3f}")
            st.metric("Recall@5", f"{result.recall_at_5:.1%}")
            st.subheader("Text → video similarity")
            st.caption("Each row is a caption; columns are videos in manifest order.")
            matrix = {"Caption": result.captions}
            matrix.update({
                f"{sample.sample_id} · {sample.caption[:25]}": [result.similarities[i][j] for i in range(len(samples))]
                for j, sample in enumerate(samples)
            })
            st.dataframe(
                matrix,
                use_container_width=True,
            )
            st.download_button("Download result JSON", output_path.read_bytes(), file_name=output_path.name, mime="application/json")
        except Exception as exc:
            st.exception(exc)

st.divider()
st.caption("MSR-VTT test subset; negative captions are other clips' positive captions.")
