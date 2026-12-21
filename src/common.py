import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/main.json").read_text(encoding="utf8"))
OUT = ROOT / "final"
CACHE = ROOT / "cache"
ARCHIVE = ROOT / "data/fiqa.zip"
MODEL = ROOT / "models/e5-small-v2"
SEEDS = CFG["seeds"]
DEPTH = CFG["depth"]
MAX_LEN = CFG["max_tokens"]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def archive_check():
    if not ARCHIVE.is_file():
        raise FileNotFoundError("Run python fetch_assets.py data first.")
    if sha(ARCHIVE.read_bytes()) != CFG["archive_sha256"]:
        raise ValueError("Wrong FiQA snapshot. Check configs/main.json.")
