#!/usr/bin/env python3
"""Evaluate BidirLM audio-to-text retrieval on a prepared audio manifest."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import typer
from rich.console import Console
from rich.table import Table

from video_embed_bench.dataset import load_audio_annotations
from video_embed_bench.evaluation import evaluate_audio, save_audio_result
from video_embed_bench.models.bidirlm import create_bidirlm_audio_backend

app = typer.Typer(help=__doc__)
console = Console()


@app.command()
def evaluate(
    dataset: Path = typer.Option(Path("dataset/audio_100/annotations.json"), "--dataset", "-d"),
    model_path: str = typer.Option("BidirLM/BidirLM-Omni-2.5B-Embedding", "--model-path"),
    device: str = typer.Option("auto", "--device"),
    output: Path = typer.Option(Path("results"), "--output", "-o"),
):
    """Rank the audio clips against their five human captions each."""
    if not dataset.is_file():
        raise typer.BadParameter(f"Manifest not found: {dataset}. Run `python scripts/prepare_100.py` first.")
    samples = load_audio_annotations(dataset)
    model = create_bidirlm_audio_backend(model_path, device)
    result = evaluate_audio(samples, model)
    path = save_audio_result(result, output)
    table = Table(title=f"Audio-text retrieval · {result.backend}")
    table.add_column("Metric")
    table.add_column("Score", justify="right")
    table.add_row("Audio clips", str(result.sample_count))
    table.add_row("Caption queries", str(result.query_count))
    table.add_row("Recall@1", f"{result.top1_accuracy:.1%}")
    table.add_row("Recall@5", f"{result.recall_at_5:.1%}")
    table.add_row("MRR", f"{result.mean_reciprocal_rank:.3f}")
    console.print(table)
    console.print(f"Saved result: [bold]{path}[/bold]")


if __name__ == "__main__":
    app()
