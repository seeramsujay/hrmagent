#!/usr/bin/env python3
"""Download GGUF model weights referenced in configs/models.yaml."""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

MODELS: dict[str, dict[str, str]] = {
    "planner": {
        "url": "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        "dest": "models/gguf/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
    },
    "coder": {
        "url": "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q5_k_m.gguf",
        "dest": "models/gguf/Qwen2.5-Coder-0.5B-Instruct-Q5_K_M.gguf",
    },
    "critic": {
        "url": "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
        "dest": "models/gguf/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
    },
}


def download_file(url: str, dest: Path, force: bool = False, dry_run: bool = False) -> None:
    """Download a file from url to dest with atomic temp-file replacement."""
    if dest.exists() and not force:
        print(f"[skip] {dest} already exists (use --force to re-download)")
        return

    if dry_run:
        print(f"[dry-run] {url} -> {dest}")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")

    print(f"[download] {url}\n        -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "hrmagent-downloader/1.0"})
    try:
        with urllib.request.urlopen(req) as resp, open(tmp_dest, "wb") as out:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 1024 * 1024
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = (downloaded / total) * 100
                    mb_done = downloaded / (1024 * 1024)
                    mb_total = total / (1024 * 1024)
                    print(f"\r  {mb_done:.1f} / {mb_total:.1f} MB ({pct:.1f}%)", end="", flush=True)
            if total > 0:
                print()
        tmp_dest.replace(dest)
        print(f"[done] {dest}")
    except (urllib.error.URLError, OSError) as exc:
        if tmp_dest.exists():
            tmp_dest.unlink()
        print(f"[error] Failed to download {url}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GGUF models for hrmagent.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=[*MODELS.keys(), "all"],
        default=["all"],
        help="Which model(s) to download (default: all)",
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root directory")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    parser.add_argument("--dry-run", action="store_true", help="Print URLs and destinations without downloading")
    args = parser.parse_args()

    selected = list(MODELS.keys()) if "all" in args.models else args.models
    for key in selected:
        spec = MODELS[key]
        download_file(spec["url"], args.root / spec["dest"], force=args.force, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
