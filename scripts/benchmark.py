#!/usr/bin/env python3
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import typer
from rich.console import Console
from dotenv import load_dotenv

from video_embed_bench.dataset import load_dataset
from video_embed_bench.evaluation import evaluate, save_result
from video_embed_bench.reporting import print_result

app = typer.Typer(help="Evaluate interchangeable video and text embedding backends.")
console = Console()
load_dotenv(ROOT / ".env")


@app.command()
def evaluate_dataset(
    dataset: Path = typer.Option(Path(os.getenv("DATASET_PATH", "dataset/msrvtt_100/annotations.json")), "--dataset", "-d"),
    backend: str = typer.Option("qwen", "--backend", help="qwen, qwen8b, cosmos, embeddinggemma2, r3d, bidirlm, or bidirlm-frames"),
    model_path: Path = typer.Option(Path(os.getenv("MODEL_PATH", "models/Qwen3-VL-Embedding-2B")), "--model-path"),
    bidirlm_model_path: Path = typer.Option(Path(os.getenv("BIDIRLM_MODEL_PATH", "models/BidirLM-Omni-2.5B-Embedding")), "--bidirlm-model-path"),
    cosmos_model_path: Path = typer.Option(Path(os.getenv("COSMOS_MODEL_PATH", "models/Cosmos-Embed1-448p-anomaly-detection")), "--cosmos-model-path"),
    embeddinggemma2_model_path: Path = typer.Option(Path(os.getenv("EMBEDDINGGEMMA2_MODEL_PATH", "models/embeddinggemma-2")), "--embeddinggemma2-model-path"),
    qwen8b_model_path: Path = typer.Option(Path("models/Qwen3-VL-Embedding-8B"), "--qwen8b-model-path"),
    output: Path = typer.Option(Path(os.getenv("RESULTS_DIR", "results")), "--output", "-o"),
    device: str = typer.Option(os.getenv("DEVICE", "auto"), "--device"),
    max_frames: int = typer.Option(int(os.getenv("MAX_FRAMES", "16")), "--max-frames", min=1, max=64),
):
    """Run paired video-to-text retrieval on a JSON manifest or JSONL manifest."""
    samples = load_dataset(dataset)
    if backend == "qwen":
        from video_embed_bench.models.qwen import create_qwen_backend
        model = create_qwen_backend(model_path, max_frames)
    elif backend == "qwen8b":
        from video_embed_bench.models.qwen8b import create_qwen8b_backend
        model = create_qwen8b_backend(qwen8b_model_path, device)
    elif backend == "cosmos":
        from video_embed_bench.models.cosmos import create_cosmos_backend
        model = create_cosmos_backend(cosmos_model_path, device)
    elif backend == "embeddinggemma2":
        from video_embed_bench.models.embeddinggemma2 import create_embeddinggemma2_backend
        model = create_embeddinggemma2_backend(embeddinggemma2_model_path, device)
    elif backend == "r3d":
        from video_embed_bench.models.r3d import create_r3d_backend
        model = create_r3d_backend(device, max_frames)
    elif backend in {"bidirlm", "bidirlm-native", "bidirlm-frames"}:
        from video_embed_bench.models.bidirlm import create_bidirlm_backend
        mode = "frame-mean" if backend == "bidirlm-frames" else "native"
        model = create_bidirlm_backend(bidirlm_model_path, max_frames, device, mode)
    else:
        raise typer.BadParameter("backend must be qwen, qwen8b, cosmos, embeddinggemma2, r3d, bidirlm, bidirlm-native, or bidirlm-frames")
    result = evaluate(samples, model)
    print_result(result)
    console.print(f"Saved detailed similarity matrix to [bold]{save_result(result, output)}[/bold]")


@app.command()
def compare(
    dataset: Path = typer.Option(Path(os.getenv("DATASET_PATH", "dataset/msrvtt_100/annotations.json")), "--dataset", "-d"),
    backend: str = typer.Option("all", "--backend", help="qwen, qwen8b, cosmos, embeddinggemma2, r3d, bidirlm-native, bidirlm-frames, bidirlm-both, or all"),
    model_path: Path = typer.Option(Path(os.getenv("MODEL_PATH", "models/Qwen3-VL-Embedding-2B")), "--model-path"),
    bidirlm_model_path: Path = typer.Option(Path(os.getenv("BIDIRLM_MODEL_PATH", "models/BidirLM-Omni-2.5B-Embedding")), "--bidirlm-model-path"),
    cosmos_model_path: Path = typer.Option(Path(os.getenv("COSMOS_MODEL_PATH", "models/Cosmos-Embed1-448p-anomaly-detection")), "--cosmos-model-path"),
    embeddinggemma2_model_path: Path = typer.Option(Path(os.getenv("EMBEDDINGGEMMA2_MODEL_PATH", "models/embeddinggemma-2")), "--embeddinggemma2-model-path"),
    qwen8b_model_path: Path = typer.Option(Path("models/Qwen3-VL-Embedding-8B"), "--qwen8b-model-path"),
    output: Path = typer.Option(Path("results/comparison.json"), "--output", "-o"),
    device: str = typer.Option(os.getenv("DEVICE", "auto"), "--device"),
    max_frames: int = typer.Option(int(os.getenv("MAX_FRAMES", "16")), "--max-frames", min=1, max=64),
):
    """Compare one or both backends and save all scores in one JSON file."""
    from dataclasses import asdict
    import gc
    import json
    samples = load_dataset(dataset)
    if backend == "all":
        names = ["qwen", "qwen8b", "cosmos", "embeddinggemma2", "r3d", "bidirlm-native", "bidirlm-frames"]
    elif backend == "bidirlm-both":
        names = ["bidirlm-native", "bidirlm-frames"]
    else:
        names = [backend]
    comparison = {"dataset": str(dataset), "sample_count": len(samples), "metrics": {}}
    for name in names:
        if name == "qwen":
            from video_embed_bench.models.qwen import create_qwen_backend
            model = create_qwen_backend(model_path, max_frames)
        elif name == "qwen8b":
            from video_embed_bench.models.qwen8b import create_qwen8b_backend
            model = create_qwen8b_backend(qwen8b_model_path, device)
        elif name == "cosmos":
            from video_embed_bench.models.cosmos import create_cosmos_backend
            model = create_cosmos_backend(cosmos_model_path, device)
        elif name == "embeddinggemma2":
            from video_embed_bench.models.embeddinggemma2 import create_embeddinggemma2_backend
            model = create_embeddinggemma2_backend(embeddinggemma2_model_path, device)
        elif name == "r3d":
            from video_embed_bench.models.r3d import create_r3d_backend
            model = create_r3d_backend(device, max_frames)
        elif name in {"bidirlm", "bidirlm-native", "bidirlm-frames"}:
            from video_embed_bench.models.bidirlm import create_bidirlm_backend
            mode = "frame-mean" if name == "bidirlm-frames" else "native"
            model = create_bidirlm_backend(bidirlm_model_path, max_frames, device, mode)
        else:
            raise typer.BadParameter("backend must be qwen, qwen8b, cosmos, embeddinggemma2, r3d, bidirlm-native, bidirlm-frames, bidirlm-both, or all")
        result = evaluate(samples, model)
        comparison["metrics"][result.backend] = {
            "recall_at_1": result.top1_accuracy,
            "recall_at_5": result.recall_at_5,
            "mean_reciprocal_rank": result.mean_reciprocal_rank,
        }
        print_result(result)
        del model
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"Saved combined comparison to [bold]{output}[/bold]")


@app.command()
def download_model(
    model_id: str = typer.Option("Qwen/Qwen3-VL-Embedding-2B", "--model-id"),
    destination: Path = typer.Option(Path("models/Qwen3-VL-Embedding-2B"), "--destination", "-d"),
):
    """Download the Hugging Face model snapshot into models/."""
    from huggingface_hub import snapshot_download
    destination.mkdir(parents=True, exist_ok=True)
    console.print(f"Downloading [bold]{model_id}[/bold] to {destination} ...")
    snapshot_download(repo_id=model_id, local_dir=str(destination))
    console.print("Model download complete.")


if __name__ == "__main__":
    app()
