#!/usr/bin/env python3
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import typer
from rich.console import Console
from dotenv import load_dotenv

from video_embed_bench.dataset import load_manifest
from video_embed_bench.evaluation import evaluate, save_result
from video_embed_bench.reporting import print_result

app = typer.Typer(help="Evaluate interchangeable video and text embedding backends.")
console = Console()
load_dotenv(ROOT / ".env")


@app.command()
def evaluate_dataset(
    dataset: Path = typer.Option(Path(os.getenv("DATASET_PATH", "data/manifest.jsonl")), "--dataset", "-d"),
    backend: str = typer.Option("qwen", "--backend", help="qwen or r3d"),
    model_path: Path = typer.Option(Path(os.getenv("MODEL_PATH", "models/Qwen3-VL-Embedding-2B")), "--model-path"),
    output: Path = typer.Option(Path(os.getenv("RESULTS_DIR", "results")), "--output", "-o"),
    device: str = typer.Option(os.getenv("DEVICE", "auto"), "--device"),
    max_frames: int = typer.Option(int(os.getenv("MAX_FRAMES", "16")), "--max-frames", min=1, max=64),
):
    """Run paired video-to-text retrieval on a JSONL manifest."""
    samples = load_manifest(dataset)
    if backend == "qwen":
        from video_embed_bench.models.qwen import create_qwen_backend
        model = create_qwen_backend(model_path, max_frames)
    elif backend == "r3d":
        from video_embed_bench.models.r3d import create_r3d_backend
        model = create_r3d_backend(device, max_frames)
    else:
        raise typer.BadParameter("backend must be 'qwen' or 'r3d'")
    result = evaluate(samples, model)
    print_result(result)
    console.print(f"Saved detailed similarity matrix to [bold]{save_result(result, output)}[/bold]")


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
