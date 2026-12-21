"""Exact E5 retrieval with a device-specific, validated document cache."""

import json
import os
import time

import numpy as np

from .common import CACHE, CFG, MAX_LEN, MODEL, dump, load, sha

os.environ.setdefault("USE_TF", "0")


def validate_vectors(v, n, width):
    if (
        v.shape != (n, width)
        or v.dtype != np.float32
        or not np.isfinite(v).all()
        or not np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid embedding cache. Rebuild with --rebuild.")


def device_name(requested):
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu.")
    return requested


class Dense:
    def __init__(self, corpus, device="auto", rebuild=False):
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer

        self.device = device_name(device)
        self.ids = list(corpus)
        if not (MODEL / "source.json").is_file():
            raise FileNotFoundError("Run python fetch_assets.py model first.")
        if load(MODEL / "source.json") != {k: CFG[k] for k in ("model", "revision")}:
            raise ValueError("Expected the pinned E5 revision in configs/main.json.")
        for name, h in CFG["files"].items():
            if sha((MODEL / name).read_bytes()) != h:
                raise ValueError(f"Checkpoint mismatch: {name}")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            MODEL, local_files_only=True, use_safetensors=True
        )
        self.model.eval().to(self.device)
        if self.device == "cuda":
            self.model.half()
        self.width = self.model.config.hidden_size
        self.batch = CFG["batch_size"]
        self.meta = {
            "revision": CFG["revision"],
            "device": self.device,
            "dtype": str(next(self.model.parameters()).dtype),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "max_tokens": MAX_LEN,
            "width": self.width,
            "batch_size": self.batch,
            "pool": "masked_mean_l2_fp32",
            "prefix": "passage: ",
            "corpus": sha(
                json.dumps(list(corpus.items()), ensure_ascii=False).encode()
            ),
        }
        folder = CACHE / self.device
        path = folder / "embeddings.npy"
        meta = folder / "metadata.json"
        idfile = folder / "doc_ids.json"
        self.built = False
        start = time.perf_counter()
        if (
            not rebuild
            and path.exists()
            and meta.exists()
            and idfile.exists()
            and load(meta) == self.meta
            and load(idfile) == self.ids
        ):
            docs = np.load(path, allow_pickle=False)
        else:
            self.built = True
            docs = self.encode(list(corpus.values()), "passage: ")
            folder.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".partial.npy")
            np.save(tmp, docs, allow_pickle=False)
            if meta.exists():
                meta.unlink()
            tmp.replace(path)
            dump(idfile, self.ids)
            dump(meta, self.meta)
        validate_vectors(docs, len(corpus), self.width)
        self.docs = torch.from_numpy(docs).to(self.device)
        self.cache_seconds = time.perf_counter() - start
        self.size = docs.nbytes
        self.query_cache = {}
        self.query_path = folder / "queries.npz"
        self.signature = sha(json.dumps(self.meta, sort_keys=True).encode())
        if not self.built and self.query_path.exists():
            with np.load(self.query_path, allow_pickle=False) as saved:
                if saved["signature"].item() == self.signature:
                    keys, vec = saved["texts"], saved["vectors"]
                    validate_vectors(vec, len(keys), self.width)
                    self.query_cache = dict(zip(keys, vec))

    def save_queries(self):
        """Persist only benchmark text and embeddings. Never cache users' input."""
        tmp = self.query_path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            texts=list(self.query_cache),
            vectors=list(self.query_cache.values()),
            signature=self.signature,
        )
        tmp.replace(self.query_path)

    def encode(self, texts, prefix):
        import torch

        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.empty((len(texts), self.width), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(order), self.batch):
                idx = order[start : start + self.batch]
                data = self.tokenizer(
                    [prefix + texts[i] for i in idx],
                    padding=True,
                    truncation=True,
                    max_length=MAX_LEN,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**data).last_hidden_state.float()
                mask = data["attention_mask"].unsqueeze(-1)
                mean = (hidden * mask).sum(1) / mask.sum(1)
                vectors[idx] = torch.nn.functional.normalize(mean, dim=1).cpu().numpy()
                if len(order) > 10000 and start % (self.batch * 200) == 0:
                    print("Encoded", start + len(idx), "/", len(order), flush=True)
        validate_vectors(vectors, len(texts), self.width)
        return vectors

    def search(self, texts, k=100, *, remember=False):
        vec = self.encode(texts, "query: ")
        if remember:
            self.query_cache.update(zip(texts, vec))
        return self.rank(vec, k)

    def query(self, text, k):
        # FP16 single-text encoding can shift close ties versus a padded batch.
        if text in self.query_cache:
            return self.rank(self.query_cache[text][None, :], k)[0]
        return self.search([text], k)[0]

    def rank(self, vec, k):
        import torch

        ranked = []
        with torch.inference_mode():
            for start in range(0, len(vec), 32):
                scores = (
                    (
                        torch.from_numpy(vec[start : start + 32]).to(self.device)
                        @ self.docs.T
                    )
                    .cpu()
                    .numpy()
                )
                for row in scores:
                    indices = np.argsort(-row, kind="stable")[:k]
                    ranked.append([(self.ids[i], float(row[i])) for i in indices])
        return ranked
