"""Fetch the public BEIR archive and the pinned E5 model without remote code."""

import argparse
import concurrent.futures
import json
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

from src.common import CFG

ROOT = Path(__file__).resolve().parent
DATA_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
MODEL_ID = "intfloat/e5-small-v2"


def request(url):
    return urlopen(
        Request(url, headers={"User-Agent": "si650-fiqa-retrieval/1.0"}), timeout=45
    )


def download(url, dest):
    if dest.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")
    with request(url) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file)
    partial.replace(dest)
    print(f"{dest.name}: {dest.stat().st_size:,} bytes", flush=True)


def model(revision=None):
    root = ROOT / "models" / "e5-small-v2"
    lock = root / "source.json"
    if lock.exists():
        previous = json.loads(lock.read_text())
        if revision and revision != previous["revision"]:
            raise ValueError(
                "Remove or move the existing checkpoint before changing revision."
            )
        revision = previous["revision"]
    if not revision:
        with request(f"https://huggingface.co/api/models/{MODEL_ID}") as response:
            revision = json.load(response)["sha"]
    names = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "model.safetensors",
    ]
    print(f"Checkpoint revision: {revision}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        list(
            pool.map(
                lambda name: download(
                    f"https://huggingface.co/{MODEL_ID}/resolve/{revision}/{name}",
                    root / name,
                ),
                names,
            )
        )
    lock.write_text(
        json.dumps({"model": MODEL_ID, "revision": revision}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "asset", choices=["data", "model", "all"], default="all", nargs="?"
    )
    parser.add_argument("--revision", default=CFG["revision"])
    args = parser.parse_args()
    if args.asset in {"data", "all"}:
        download(DATA_URL, ROOT / "data" / "fiqa.zip")
    if args.asset in {"model", "all"}:
        model(args.revision)
