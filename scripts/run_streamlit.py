#!/usr/bin/env python3
"""Start the Streamlit interface and print its local URL."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", default="127.0.0.1", help="Bind address (default: localhost only).")
    parser.add_argument("--port", type=int, default=8501, help="Web port (default: 8501).")
    args = parser.parse_args()

    display_host = "localhost" if args.address in {"127.0.0.1", "0.0.0.0"} else args.address
    print(f"Open VideoEmbedBench: http://{display_host}:{args.port}", flush=True)
    result = subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
            f"--server.address={args.address}",
            f"--server.port={args.port}",
            "--server.headless=true",
        ],
        cwd=ROOT,
        check=False,
    )
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
