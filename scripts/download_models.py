#!/usr/bin/env python3
"""Download the benchmark's Hugging Face models into the local models/ folder."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "qwen": ("Qwen/Qwen3-VL-Embedding-2B", ROOT / "models/Qwen3-VL-Embedding-2B"),
    "qwen8b": ("Qwen/Qwen3-VL-Embedding-8B", ROOT / "models/Qwen3-VL-Embedding-8B"),
    "bidirlm": (
        "BidirLM/BidirLM-Omni-2.5B-Embedding",
        ROOT / "models/BidirLM-Omni-2.5B-Embedding",
    ),
    "cosmos": (
        "nvidia/Cosmos-Embed1-448p-anomaly-detection",
        ROOT / "models/Cosmos-Embed1-448p-anomaly-detection",
    ),
    "embeddinggemma2": (
        "google/embeddinggemma-2",
        ROOT / "models/embeddinggemma-2",
    ),
}


def download(name: str, force: bool = False) -> Path:
    repo_id, destination = MODELS[name]
    destination.mkdir(parents=True, exist_ok=True)
    # snapshot_download displays per-file byte progress, and resumes interrupted
    # downloads in its local cache. Reuse a completed local snapshot by default.
    if not force and any(destination.iterdir()):
        logging.info("Checking/resuming existing model directory: %s", destination)
    logging.info("Downloading %s into %s", repo_id, destination)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(destination),
        force_download=force,
        ignore_patterns=["onnx/**"] if name == "cosmos" else None,
    )
    logging.info("Model ready: %s", destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("all", *MODELS), default="all",
        help="Which model to download (default: all).",
    )
    parser.add_argument("--force", action="store_true", help="Refresh the local snapshot.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    names = MODELS if args.model == "all" else (args.model,)
    for name in names:
        download(name, force=args.force)


if __name__ == "__main__":
    main()
