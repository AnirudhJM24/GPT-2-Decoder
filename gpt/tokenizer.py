"""Byte-pair encoding (BPE), written from scratch.

WHY BPE AT ALL?
---------------
A character-level model has a tiny vocabulary but needs a huge context to say
anything (``"transformer"`` costs 11 steps). A word-level model has a short
context but a vocabulary in the millions and no way to spell a word it has never
seen. BPE sits in between: start from raw *bytes* (256 symbols, so nothing is
ever out-of-vocabulary, not even emoji or Cyrillic), then repeatedly glue
together the most frequent adjacent pair of symbols and add the result to the
vocabulary. Frequent words end up as single tokens; rare words fall back to
sub-word pieces; garbage falls back to bytes.

THE ALGORITHM
-------------
Training::

    "the cat sat" -> pre-tokenise -> ["the", " cat", " sat"]
                  -> to bytes     -> [(t,h,e), ( ,c,a,t), ( ,s,a,t)]
    repeat vocab_size - 256 times:
        find the most frequent adjacent pair across the whole corpus, e.g. (a,t)
        record the merge   (a,t) -> "at"
        rewrite every occurrence

Encoding replays the recorded merges in the order they were learned. Decoding is
just "look up the bytes for each id and concatenate".

THE ONE PERFORMANCE TRICK
-------------------------
The naive loop is O(vocab * corpus): for every merge you rescan the entire text.
On 40 MB that is hopeless in Python. Two changes make it practical:

1. Collapse the corpus into a *word frequency table*. "the" appearing 900k times
   is one entry with count 900k, not 900k separate sequences.
2. Keep an incremental index: ``pair_counts`` (how often each pair occurs) plus
   ``pair_to_words`` (which words contain it). After a merge, only touch the
   words that actually contained the merged pair, and only adjust the counts of
   the pairs immediately adjacent to it.

A lazy max-heap gives us the top pair without rescanning the count table each
round; entries can go stale, so we re-validate on pop.

PRE-TOKENISATION
----------------
Before BPE ever runs we split text with GPT-2's regex. This is what stops merges
from crossing word boundaries (you never want a single token for ``"dog. The"``)
and it is why almost every token in a GPT vocabulary starts with a leading
space -- ``" the"`` and ``"the"`` are genuinely different tokens.
"""

from __future__ import annotations

import heapq
import json
import os
import time
from collections import defaultdict
from typing import Iterable, Iterator

import regex as re

# GPT-2's pre-tokenisation pattern. Reading it left to right:
#   's|'t|'re|'ve|'m|'ll|'d   common English contractions kept whole
#   ?\p{L}+                   a run of letters, optionally with one leading space
#   ?\p{N}+                   a run of digits, optionally with one leading space
#   ?[^\s\p{L}\p{N}]+         a run of punctuation/symbols, optional leading space
#   \s+(?!\S)|\s+             trailing whitespace, and any other whitespace run
GPT2_SPLIT_PATTERN = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

# Reserved ids appended after the byte range and the learned merges.
SPECIAL_TOKENS = {"<|endoftext|>": None}  # id assigned at the end of training


class BPETokenizer:
    """A byte-level BPE tokenizer.

    Attributes
    ----------
    merges : dict[(int, int), int]
        ``(left_id, right_id) -> new_id``, in the order they were learned. The
        insertion order *is* the merge priority.
    vocab : dict[int, bytes]
        ``id -> byte string``. Ids 0..255 are the raw bytes.
    """

    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}
        self.pattern = GPT2_SPLIT_PATTERN
        self._compiled = re.compile(self.pattern)
        self._encode_cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ size
    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    def __len__(self) -> int:
        return self.vocab_size

    # ------------------------------------------------------------- training
    def train(self, text: str, vocab_size: int, verbose: bool = True) -> "BPETokenizer":
        """Learn ``vocab_size - 256 - len(specials)`` merges from ``text``."""
        n_special = len(SPECIAL_TOKENS)
        n_merges = vocab_size - 256 - n_special
        assert n_merges > 0, f"vocab_size must exceed {256 + n_special}"

        t0 = time.time()
        word_freqs = self._pretokenize_counts(text)
        if verbose:
            total_words = sum(word_freqs.values())
            print(
                f"[bpe] pre-tokenised {len(text)/1e6:.1f}M chars -> "
                f"{total_words:,} words ({len(word_freqs):,} unique) in {time.time()-t0:.1f}s"
            )

        # Parallel arrays: words[i] is a list of symbol ids, freqs[i] its count.
        words: list[list[int]] = [list(w) for w in word_freqs]
        freqs: list[int] = list(word_freqs.values())

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for i, sym in enumerate(words):
            f = freqs[i]
            for pair in zip(sym, sym[1:]):
                pair_counts[pair] += f
                pair_to_words[pair].add(i)

        # Lazy max-heap: python's heapq is a min-heap, so store negated counts.
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        t0 = time.time()
        for k in range(n_merges):
            pair = self._pop_best(heap, pair_counts)
            if pair is None:
                if verbose:
                    print(f"[bpe] corpus exhausted after {k} merges")
                break
            new_id = 256 + k
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

            self._apply_merge(pair, new_id, words, freqs, pair_counts, pair_to_words, heap)

            if verbose and (k + 1) % 1000 == 0:
                piece = self.vocab[new_id].decode("utf-8", errors="replace")
                print(
                    f"[bpe] merge {k+1:>5}/{n_merges}  {pair} -> {new_id}  "
                    f"{piece!r}  ({time.time()-t0:.0f}s)"
                )

        for j, tok in enumerate(SPECIAL_TOKENS):
            self.special_tokens[tok] = 256 + len(self.merges) + j

        if verbose:
            print(
                f"[bpe] done: {len(self.merges):,} merges, vocab {self.vocab_size:,}, "
                f"{time.time()-t0:.0f}s"
            )
        return self

    def _pretokenize_counts(self, text: str) -> dict[tuple[int, ...], int]:
        counts: dict[tuple[int, ...], int] = defaultdict(int)
        for chunk in self._compiled.findall(text):
            counts[tuple(chunk.encode("utf-8"))] += 1
        return counts

    @staticmethod
    def _pop_best(
        heap: list[tuple[int, tuple[int, int]]], pair_counts: dict[tuple[int, int], int]
    ) -> tuple[int, int] | None:
        """Pop the genuinely-most-frequent pair, discarding stale heap entries."""
        while heap:
            neg_count, pair = heapq.heappop(heap)
            if pair_counts.get(pair, 0) == -neg_count and -neg_count > 0:
                return pair
        return None

    @staticmethod
    def _apply_merge(
        pair: tuple[int, int],
        new_id: int,
        words: list[list[int]],
        freqs: list[int],
        pair_counts: dict[tuple[int, int], int],
        pair_to_words: dict[tuple[int, int], set[int]],
        heap: list[tuple[int, tuple[int, int]]],
    ) -> None:
        """Rewrite every word containing ``pair``, adjusting neighbour counts.

        The subtle bit: merging (a,b) inside ``x a b y`` destroys the pairs
        (x,a) and (b,y) and creates (x,new) and (new,y). Only those neighbours
        change, so we do not have to recount anything else.
        """
        touched = pair_to_words.pop(pair, set())
        pair_counts.pop(pair, None)

        for wi in touched:
            sym = words[wi]
            f = freqs[wi]

            out: list[int] = []
            i = 0
            changed = False
            while i < len(sym):
                if i < len(sym) - 1 and sym[i] == pair[0] and sym[i + 1] == pair[1]:
                    out.append(new_id)
                    i += 2
                    changed = True
                else:
                    out.append(sym[i])
                    i += 1
            if not changed:
                continue

            # Decrement every pair of the old word, increment every pair of the new.
            for p in zip(sym, sym[1:]):
                if p == pair:
                    continue
                pair_counts[p] = pair_counts.get(p, 0) - f
                if pair_counts[p] <= 0:
                    pair_counts.pop(p, None)
                    pair_to_words.pop(p, None)
                else:
                    heapq.heappush(heap, (-pair_counts[p], p))
            for p in zip(out, out[1:]):
                pair_counts[p] = pair_counts.get(p, 0) + f
                pair_to_words[p].add(wi)
                heapq.heappush(heap, (-pair_counts[p], p))

            words[wi] = out

    # ------------------------------------------------------------- encoding
    def _encode_chunk(self, piece: str) -> list[int]:
        """BPE a single pre-token by replaying merges in learned order."""
        ids = list(piece.encode("utf-8"))
        while len(ids) >= 2:
            # Of all adjacent pairs present, greedily apply the one learned earliest.
            best = min(
                (self.merges.get(p, float("inf")), p) for p in zip(ids, ids[1:])
            )
            rank, pair = best
            if rank == float("inf"):
                break
            new_id = self.merges[pair]
            merged: list[int] = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def encode(self, text: str, allowed_special: bool = True) -> list[int]:
        if allowed_special and self.special_tokens:
            specials = "|".join(re.escape(s) for s in self.special_tokens)
            parts = re.split(f"({specials})", text)
        else:
            parts = [text]

        out: list[int] = []
        for part in parts:
            if part in self.special_tokens:
                out.append(self.special_tokens[part])
                continue
            for piece in self._compiled.findall(part):
                cached = self._encode_cache.get(piece)
                if cached is None:
                    cached = self._encode_chunk(piece)
                    if len(self._encode_cache) < 500_000:
                        self._encode_cache[piece] = cached
                out.extend(cached)
        return out

    def encode_iter(self, texts: Iterable[str]) -> Iterator[int]:
        for t in texts:
            yield from self.encode(t)

    # ------------------------------------------------------------- decoding
    def decode(self, ids: Iterable[int]) -> str:
        inv_special = {v: k for k, v in self.special_tokens.items()}
        parts: list[bytes] = []
        for i in ids:
            i = int(i)
            if i in inv_special:
                parts.append(inv_special[i].encode("utf-8"))
            else:
                parts.append(self.vocab[i])
        # errors="replace": a token boundary can land mid-codepoint during
        # streaming generation, and crashing on that would be unhelpful.
        return b"".join(parts).decode("utf-8", errors="replace")

    def tokens(self, ids: Iterable[int]) -> list[str]:
        """Per-id strings -- handy for visualising how text got split."""
        inv_special = {v: k for k, v in self.special_tokens.items()}
        return [
            inv_special.get(int(i)) or self.vocab[int(i)].decode("utf-8", errors="replace")
            for i in ids
        ]

    # -------------------------------------------------------- serialisation
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "pattern": self.pattern,
            "special_tokens": self.special_tokens,
            # JSON keys must be strings: store merges as "left right" -> id
            "merges": {f"{a} {b}": i for (a, b), i in self.merges.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        tok = cls()
        tok.pattern = payload["pattern"]
        tok._compiled = re.compile(tok.pattern)
        tok.special_tokens = {k: int(v) for k, v in payload["special_tokens"].items()}
        for key, new_id in payload["merges"].items():
            a, b = (int(x) for x in key.split())
            tok.merges[(a, b)] = int(new_id)
            tok.vocab[int(new_id)] = tok.vocab[a] + tok.vocab[b]
        return tok

    # ---------------------------------------------------------------- stats
    def compression_report(self, text: str) -> dict[str, float]:
        ids = self.encode(text)
        n_bytes = len(text.encode("utf-8"))
        return {
            "chars": len(text),
            "bytes": n_bytes,
            "tokens": len(ids),
            "bytes_per_token": n_bytes / max(len(ids), 1),
            "chars_per_token": len(text) / max(len(ids), 1),
        }


# ---------------------------------------------------------------------------
# CLI: python -m gpt.tokenizer train --input data/corpus.txt --vocab-size 8192
# ---------------------------------------------------------------------------
def _main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Train or inspect the BPE tokenizer")
    sub = p.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--input", required=True)
    tr.add_argument("--out", default="data/tokenizer.json")
    tr.add_argument("--vocab-size", type=int, default=8192)
    tr.add_argument("--max-bytes", type=int, default=0, help="0 = use whole file")

    ins = sub.add_parser("inspect")
    ins.add_argument("--tokenizer", default="data/tokenizer.json")
    ins.add_argument("--text", default="The quick brown fox jumps over the lazy dog.")

    args = p.parse_args()

    if args.cmd == "train":
        with open(args.input, encoding="utf-8") as f:
            text = f.read(args.max_bytes) if args.max_bytes else f.read()
        tok = BPETokenizer().train(text, vocab_size=args.vocab_size)
        tok.save(args.out)
        print(f"[bpe] saved -> {args.out}")
        rep = tok.compression_report(text[:1_000_000])
        print(f"[bpe] compression on 1MB sample: {rep['bytes_per_token']:.2f} bytes/token")
    else:
        tok = BPETokenizer.load(args.tokenizer)
        ids = tok.encode(args.text)
        print(f"vocab_size = {tok.vocab_size}")
        print(f"text       = {args.text!r}")
        print(f"ids        = {ids}")
        print("tokens     = " + " | ".join(tok.tokens(ids)))
        assert tok.decode(ids) == args.text, "roundtrip failed!"
        print("roundtrip  = OK")


if __name__ == "__main__":
    _main()
