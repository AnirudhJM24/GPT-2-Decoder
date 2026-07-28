"""Tests for the BPE tokenizer.

The one property that must never break is lossless roundtripping: for *any*
input, ``decode(encode(x)) == x``. Byte-level BPE gives you this for free, which
is exactly why it is worth the extra machinery over a word or character
vocabulary -- there is no UNK token and no input it cannot represent.
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpt.tokenizer import BPETokenizer

CORPUS = (
    "the cat sat on the mat. the cat ate the rat.\n"
    "The quick brown fox jumps over the lazy dog. "
    "She sells sea shells by the sea shore, and the shells she sells are sea shells.\n"
) * 60


def _trained(vocab_size: int = 400) -> BPETokenizer:
    return BPETokenizer().train(CORPUS, vocab_size=vocab_size, verbose=False)


def test_merges_learned_and_vocab_size():
    tok = _trained(400)
    # This corpus is tiny and highly repetitive, so BPE runs out of pairs worth
    # merging long before 400 ids. Stopping early is correct behaviour: the
    # vocabulary is whatever the *data* supports, not whatever you asked for.
    assert tok.vocab_size <= 400
    assert len(tok.vocab) == 256 + len(tok.merges)
    assert tok.vocab_size == len(tok.vocab) + 1  # + the one special token
    assert len(tok.merges) > 20

    # The most frequent pair here sits inside "the", so it should merge early.
    first_pieces = [tok.vocab[256 + i].decode("utf-8", "replace") for i in range(6)]
    assert any("th" in p or "he" in p for p in first_pieces), first_pieces
    print(f"ok  learned {len(tok.merges)} merges, first pieces: {first_pieces}")


def test_merge_ids_are_contiguous_and_ordered():
    """Merge ids must be 256, 257, ... in learning order.

    Encoding replays merges by *rank*, so a gap or a reordering here silently
    changes every encoding the tokenizer will ever produce.
    """
    tok = _trained()
    ids = list(tok.merges.values())
    assert ids == list(range(256, 256 + len(ids)))
    for (a, b), new_id in tok.merges.items():
        assert a < new_id and b < new_id, "a merge must be built from earlier ids"
        assert tok.vocab[new_id] == tok.vocab[a] + tok.vocab[b]
    print(f"ok  {len(ids)} merge ids are contiguous, ordered, and self-consistent")


def test_roundtrip_ascii():
    tok = _trained()
    for text in ["the cat sat", "", "a", "\n\n", "The quick brown fox!", "   spaces   "]:
        assert tok.decode(tok.encode(text)) == text, repr(text)
    print("ok  ascii roundtrip")


def test_roundtrip_unicode_and_bytes():
    """Nothing is out of vocabulary -- ids 0..255 cover every possible byte."""
    tok = _trained()
    for text in ["héllo wörld", "日本語のテキスト", "emoji 🎉🚀", "mixed ünïcödé ok", "→←↑↓"]:
        ids = tok.encode(text)
        assert tok.decode(ids) == text, repr(text)
        assert all(0 <= i < tok.vocab_size for i in ids)
    print("ok  unicode roundtrip (byte fallback works)")


def test_compression_beats_bytes():
    tok = _trained(500)
    rep = tok.compression_report(CORPUS)
    assert rep["bytes_per_token"] > 1.5, rep
    print(f"ok  compression {rep['bytes_per_token']:.2f} bytes/token")


def test_pretokenization_never_merges_across_words():
    """No learned token may contain a space in the middle.

    GPT-2's regex attaches a leading space to a word, so ' the' is legal -- but a
    token spanning 'dog. The' would let the model treat a sentence boundary as
    one atom, which is exactly what pre-tokenisation exists to prevent.
    """
    tok = _trained(600)
    for i, b in tok.vocab.items():
        if i < 256:
            continue
        s = b.decode("utf-8", errors="replace")
        assert " " not in s[1:], f"token {i} spans a word boundary: {s!r}"
    print("ok  no token spans a word boundary")


def test_special_token():
    tok = _trained()
    eot = "<|endoftext|>"
    ids = tok.encode(f"a{eot}b")
    assert tok.special_tokens[eot] in ids
    assert tok.decode(ids) == f"a{eot}b"
    # The special token must be exactly one id, not spelled out byte by byte.
    assert len(tok.encode(eot)) == 1
    print("ok  special token is atomic and roundtrips")


def test_save_load_roundtrip():
    tok = _trained()
    text = "the cat sat on the mat with ünïcödé 🎉"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tok.json")
        tok.save(path)
        loaded = BPETokenizer.load(path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode(text) == tok.encode(text)
    assert loaded.decode(loaded.encode(text)) == text
    print("ok  save/load preserves encodings exactly")


def test_encode_is_deterministic():
    tok = _trained()
    text = "the cat sat on the mat"
    assert tok.encode(text) == tok.encode(text)
    # Encoding a concatenation must equal concatenating the encodings, because
    # pre-tokenisation splits on word boundaries either way.
    assert tok.encode("the cat") + tok.encode(" sat") == tok.encode("the cat sat")
    print("ok  encoding is deterministic and splits consistently")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nall tokenizer tests passed")
