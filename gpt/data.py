"""Corpus download, tokenisation, and batching.

The pipeline is deliberately the same one every "train a small GPT" project uses,
because it is the one that scales:

    raw text  ->  BPE  ->  one flat uint16 array on disk  ->  np.memmap  ->  batches

Why a *flat* array of ids rather than a list of documents? Because a language
model does not care about document boundaries during pretraining -- it wants a
continuous stream to cut random windows out of. Storing it flat means a batch is
just ``ix = random ints; x = arr[ix : ix+T]``, with no padding, no ragged
tensors, and no per-example bookkeeping.

Why uint16? Our vocabulary is 8192, which fits in 16 bits. 40 MB of text becomes
roughly 10M tokens = 20 MB on disk instead of 80 MB as int64. And np.memmap
means we never load it into RAM at all -- the OS pages in only the windows we
actually touch, so this exact code works unchanged on a 100 GB corpus.
"""

from __future__ import annotations

import os
import time
import urllib.request

import numpy as np
import torch

from .tokenizer import BPETokenizer

DATA_DIR = os.environ.get("GPT_DATA_DIR", "data")

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

# Project Gutenberg ids, public domain, chosen for variety of author and register.
# We download in this order until the target size is reached, so the corpus is
# reproducible: same target size -> same books.
GUTENBERG_IDS = [
    1342, 84, 1661, 2701, 98, 11, 1400, 74, 76, 5200, 174, 345, 43, 1080, 2542,
    1260, 158, 161, 141, 105, 1232, 4300, 2600, 135, 46, 205, 16328, 120, 30254,
    2814, 1727, 6130, 3600, 100, 1497, 3207, 10, 2591, 1952, 215, 2148, 55, 33,
    768, 219, 1184, 244, 209, 829, 730, 863, 1998, 408, 25344, 36, 35, 5230,
    2852, 1250, 20228, 3296, 996, 8800, 28054, 2680, 4363, 902, 1322, 23, 160,
    271, 507, 514, 521, 543, 550, 564, 580, 600, 696, 766, 786, 917, 969, 1023,
    1155, 1257, 1289, 1399, 1404, 1513, 1524, 1533, 1600, 1656, 1695, 1934,
    2000, 2009, 2039, 2413, 2554, 2638, 2891, 3070, 3176, 3825, 4217, 4507,
    5658, 6593, 7370, 8492, 9296, 11030, 12699, 14591, 16643, 19033, 21279,
]

GUTENBERG_START = "*** START OF TH"
GUTENBERG_END = "*** END OF TH"


# ---------------------------------------------------------------------------
# Acquisition
# ---------------------------------------------------------------------------
def _fetch(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "gpt2-decoder-edu/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def _strip_gutenberg_boilerplate(text: str) -> str:
    """Cut the licence header/footer so the model does not learn to recite it."""
    i = text.find(GUTENBERG_START)
    if i != -1:
        i = text.find("\n", i)
        text = text[i + 1 :]
    j = text.find(GUTENBERG_END)
    if j != -1:
        text = text[:j]
    return text.strip()


def _normalise(text: str) -> str:
    """Light cleanup only.

    Resist the urge to lowercase or strip punctuation: a byte-level BPE handles
    all of it, and throwing away case means the model can never learn that
    sentences start with a capital.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text


def build_gutenberg_corpus(target_mb: float = 40.0, out_path: str | None = None) -> str:
    """Download public-domain books until the corpus reaches ``target_mb``."""
    out_path = out_path or os.path.join(DATA_DIR, "gutenberg40.txt")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0.9 * target_mb * 2**20:
        print(f"[data] reusing {out_path} ({os.path.getsize(out_path)/2**20:.1f} MB)")
        return out_path

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    target_bytes = int(target_mb * 2**20)
    total, kept, t0 = 0, 0, time.time()

    with open(out_path, "w", encoding="utf-8") as out:
        for book_id in GUTENBERG_IDS:
            if total >= target_bytes:
                break
            for url in (
                f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
                f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
            ):
                try:
                    raw = _fetch(url)
                except Exception:
                    continue
                body = _normalise(_strip_gutenberg_boilerplate(raw))
                if len(body) < 20_000:  # download failed or the book is a stub
                    continue
                out.write(body)
                out.write("\n\n<|endoftext|>\n\n")  # explicit document boundary
                total += len(body.encode("utf-8"))
                kept += 1
                print(
                    f"[data] {kept:>3} books  id={book_id:<6} "
                    f"+{len(body)/1e3:>7.0f}KB  total {total/2**20:>5.1f}MB",
                    flush=True,
                )
                break

    print(f"[data] corpus: {kept} books, {total/2**20:.1f} MB in {time.time()-t0:.0f}s -> {out_path}")
    return out_path


def build_tinyshakespeare(out_path: str | None = None) -> str:
    out_path = out_path or os.path.join(DATA_DIR, "tinyshakespeare.txt")
    if os.path.exists(out_path):
        return out_path
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    text = _normalise(_fetch(TINY_SHAKESPEARE_URL))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[data] tinyshakespeare: {len(text)/2**20:.2f} MB -> {out_path}")
    return out_path


DATASETS = {
    "gutenberg40": lambda: build_gutenberg_corpus(40.0),
    "tinyshakespeare": build_tinyshakespeare,
}


# ---------------------------------------------------------------------------
# Tokenise to disk
# ---------------------------------------------------------------------------
def prepare(
    dataset: str = "gutenberg40",
    vocab_size: int = 8192,
    val_fraction: float = 0.01,
    tokenizer_bytes: int = 12_000_000,
    data_dir: str = DATA_DIR,
) -> dict:
    """Download -> train BPE -> encode -> write ``train.bin`` / ``val.bin``.

    ``tokenizer_bytes`` caps how much text the BPE trainer sees. Merge statistics
    converge long before you have seen 40 MB, and capping keeps tokenizer
    training to a minute or two instead of ten.

    The split is a single contiguous tail, not a random shuffle of windows.
    Random windows would overlap between train and val and quietly leak, making
    your validation perplexity a flattering lie.
    """
    os.makedirs(data_dir, exist_ok=True)
    txt_path = DATASETS[dataset]()
    with open(txt_path, encoding="utf-8") as f:
        text = f.read()
    print(f"[data] {dataset}: {len(text)/1e6:.1f}M chars, {len(text.encode('utf-8'))/2**20:.1f} MB")

    tok_path = os.path.join(data_dir, f"tokenizer-{dataset}-{vocab_size}.json")
    if os.path.exists(tok_path):
        tok = BPETokenizer.load(tok_path)
        print(f"[data] reusing tokenizer {tok_path} (vocab {tok.vocab_size})")
    else:
        tok = BPETokenizer().train(text[:tokenizer_bytes], vocab_size=vocab_size)
        tok.save(tok_path)

    t0 = time.time()
    ids = tok.encode(text)
    print(
        f"[data] encoded {len(ids):,} tokens in {time.time()-t0:.0f}s "
        f"({len(text.encode('utf-8'))/len(ids):.2f} bytes/token)"
    )

    assert tok.vocab_size <= 2**16, "uint16 storage assumes vocab < 65536"
    arr = np.array(ids, dtype=np.uint16)
    n_val = int(len(arr) * val_fraction)
    train_arr, val_arr = arr[:-n_val], arr[-n_val:]

    train_path = os.path.join(data_dir, f"{dataset}-train.bin")
    val_path = os.path.join(data_dir, f"{dataset}-val.bin")
    train_arr.tofile(train_path)
    val_arr.tofile(val_path)

    meta = {
        "dataset": dataset,
        "tokenizer": tok_path,
        "vocab_size": tok.vocab_size,
        "train_tokens": int(len(train_arr)),
        "val_tokens": int(len(val_arr)),
        "bytes_per_token": len(text.encode("utf-8")) / len(ids),
        "train_bin": train_path,
        "val_bin": val_path,
    }
    print(
        f"[data] train {len(train_arr):,} tokens -> {train_path}\n"
        f"[data] val   {len(val_arr):,} tokens -> {val_path}"
    )
    return meta


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------
class TokenStream:
    """Random fixed-length windows out of a memory-mapped token array.

    ``y`` is ``x`` shifted by one: at every position the model predicts the next
    token, so a single (B, T) batch supplies B*T training signals rather than B.
    That density is the whole reason next-token prediction is such an efficient
    objective.
    """

    def __init__(self, path: str, block_size: int, device: str = "cpu") -> None:
        self.path = path
        self.block_size = block_size
        self.device = device
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        assert len(self.data) > block_size + 1, f"{path} too small for block_size {block_size}"

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(self, batch_size: int, generator: np.random.Generator | None = None):
        g = generator if generator is not None else np.random.default_rng()
        ix = g.integers(0, len(self.data) - self.block_size - 1, size=batch_size)
        x = np.stack([self.data[i : i + self.block_size] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1 : i + 1 + self.block_size] for i in ix]).astype(np.int64)
        x_t, y_t = torch.from_numpy(x), torch.from_numpy(y)
        if self.device.startswith("cuda"):
            # pin_memory + non_blocking lets the H2D copy overlap with compute
            x_t = x_t.pin_memory().to(self.device, non_blocking=True)
            y_t = y_t.pin_memory().to(self.device, non_blocking=True)
        else:
            x_t, y_t = x_t.to(self.device), y_t.to(self.device)
        return x_t, y_t


def _main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Build the training corpus")
    p.add_argument("--dataset", default="gutenberg40", choices=list(DATASETS))
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--val-fraction", type=float, default=0.01)
    p.add_argument("--tokenizer-bytes", type=int, default=12_000_000)
    args = p.parse_args()

    meta = prepare(
        dataset=args.dataset,
        vocab_size=args.vocab_size,
        val_fraction=args.val_fraction,
        tokenizer_bytes=args.tokenizer_bytes,
    )
    print("\n" + "\n".join(f"  {k:<16} {v}" for k, v in meta.items()))


if __name__ == "__main__":
    _main()
