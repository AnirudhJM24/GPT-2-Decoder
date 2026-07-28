# 1. The tokenizer: turning text into integers

> Code: [`gpt/tokenizer.py`](../gpt/tokenizer.py) · Tests: [`tests/test_tokenizer.py`](../tests/test_tokenizer.py)

A language model does not see text. It sees a sequence of integers, and the
choice of *which* integers is the first real design decision in the whole
pipeline.

## Why not the obvious options

**Characters.** Vocabulary of ~100. Nothing is unrepresentable, but every word
costs 5-10 timesteps. Since attention is quadratic in sequence length, you pay
25-100x for the same amount of actual text, and the model burns capacity
learning to spell.

**Words.** Vocabulary in the millions, a giant embedding matrix, and the first
word you have never seen becomes `<UNK>` — information destroyed at the input
layer, before the model has a chance.

**Bytes.** Vocabulary of exactly 256. Nothing is out of vocabulary ever, but a
UTF-8 emoji is four timesteps and you have the character problem, worse.

## What BPE does instead

Start from bytes, then repeatedly merge the most frequent adjacent pair:

```
corpus: "the cat sat on the mat"

step 0   t h e _ c a t _ s a t _ o n _ t h e _ m a t
step 1   (t,h) is the most common pair  ->  merge to "th"
step 2   (th,e)                         ->  merge to "the"
step 3   (a,t)                          ->  merge to "at"
...
```

After 8,000 merges, common words are single tokens, rarer words are a couple of
sub-word pieces, and anything truly unseen still falls back to bytes. You get
word-level efficiency and byte-level coverage at the same time.

On this repo's 40 MB corpus, an 8K vocabulary reaches **3.4 bytes per token** —
each token carries about 3.4x more text than a byte would, which means about 3.4x
more context in the same 256-token window.

![Token length distribution](../plots/15-tokenizer-lengths.png)

## The pre-tokenizer matters more than it looks

Before BPE runs at all, GPT-2's regex splits text into chunks:

```python
r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

Merges never cross those boundaries. Without it, BPE would happily learn a
single token for `"dog. The"` because that string is frequent — and then the
model would have to treat a sentence boundary as an indivisible atom.

Note the ` ?` at the start of several branches: a leading space is attached to
the *following* word. This is why `"the"` and `" the"` are different tokens in
every GPT vocabulary, and why prompts ending in a trailing space often generate
noticeably worse text — you have forced the model onto the rare, unnatural
branch of the vocabulary.

Try it:

```bash
python -m gpt.tokenizer inspect --text "The quick brown fox — ünïcödé 🎉"
```

```
tokens = The |  quick |  brown |  fox |   | � | � | � |   | � | � | n ...
```

The replacement characters are not a bug. Those are individual *bytes* of a
multi-byte UTF-8 sequence, each a valid token. Concatenate them and the original
text comes back exactly — `decode(encode(x)) == x` for any `x`, which is the
property [`test_roundtrip_unicode_and_bytes`](../tests/test_tokenizer.py) checks.

## The performance trick

The naive training loop rescans the whole corpus once per merge: 8,000 merges x
40 MB is hopeless in Python. Two changes make it finish in 14 seconds:

1. **Collapse to a word-frequency table.** `"the"` appearing 900,000 times is one
   entry with a count, not 900,000 sequences.
2. **Keep an incremental index.** `pair_counts` (how often each pair occurs) plus
   `pair_to_words` (which words contain it). After merging `(a,b)` inside
   `x a b y`, only the pairs `(x,a)` and `(b,y)` change — so touch only the words
   that contained the merged pair, and only adjust their immediate neighbours.

A lazy max-heap supplies the top pair without rescanning the count table. Heap
entries go stale as counts change, so `_pop_best` re-validates against
`pair_counts` on pop and discards anything that no longer matches.

## Things worth trying

- Train at `--vocab-size 1024` and `16384` and compare `bytes_per_token`. The
  returns diminish sharply — that curve is why 32K–128K is the usual choice.
- Print `tok.tokens(ids)` for a number like `1234567`. Numbers tokenize badly,
  which is a real and much-discussed cause of arithmetic errors in LLMs.
- Encode the same word with and without a leading space and compare the ids.

---

Next: [2. The transformer](02-transformer.md)
