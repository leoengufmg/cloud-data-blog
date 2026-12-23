---
layout: post
title: "Tokenizing and batching a text dataset"
description: "minigpt.cu gets its training data: a character-level tokenizer that writes train and validation token files, and a seeded loader that samples random (B, T) input and target batches."
date: 2026-12-23 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: 4
domains: [Foundations]
tags: [cuda, gpu, llm, open-source]
---

A GPT never sees text. It sees integers, and it learns one thing: given the integers so far, predict the next one. Today minigpt.cu gets the pipeline that produces those integers: a character-level tokenizer that turns any text file into train and validation token files, and a small loader that samples random batches of inputs and next-token targets, ready to copy to the GPU.

Below: how character-level tokenization works, why the validation split is one contiguous stretch of text, what the binary token file looks like byte by byte, and how one window of T + 1 tokens becomes T training examples.

<!--more-->

## Character-level tokenization

A **tokenizer** maps text to a sequence of integer ids from a fixed vocabulary, and back. GPT-2 uses byte-pair encoding with a vocabulary of 50,257 tokens, where frequent words and word pieces get their own id. minigpt.cu starts with the simplest scheme that works: **one token per character**. The vocabulary is every distinct character in the corpus, sorted, and a character's id is its position in that list.

`tools/prepare_data.py`

```python
def build_vocab(text):
    """Sorted list of the distinct characters (Unicode code points) in text."""
    return sorted(set(text))


def encode(text, stoi):
    return [stoi[ch] for ch in text]


def decode(ids, itos):
    return "".join(itos[i] for i in ids)
```

`itos` ("int to string") is the sorted list, and `stoi` is the reverse dictionary. For the text `hello world` the vocabulary has 8 characters:

```text
itos = [' ', 'd', 'e', 'h', 'l', 'o', 'r', 'w']
ids  =   0    1    2    3    4    5    6    7
```

So `hello` encodes to `3 2 4 4 5`, and decoding gives the text back exactly. The trade-off is sequence length: a character-level model needs more tokens to cover the same text than a BPE model, so each step of context carries less meaning. In exchange there is no tokenizer to train, no unknown tokens, and the vocabulary is small enough to inspect by eye.

<div class="callout callout-trap" markdown="1">
**Common trap.** Building the vocabulary from `set(text)` without sorting. Python randomizes string hashing per process, so the order of a set of characters can change between runs, and the same text would get different ids. Sorting makes the ids a pure function of the text.
</div>

## Preparing train and validation splits

Training loss alone cannot tell you whether a model is learning the language or memorizing the corpus. A **validation set**, text the model never trains on, answers that: when validation loss stops falling while training loss keeps going down, the model is overfitting.

The split has to be done with care, because training samples are overlapping windows. If train and validation windows were drawn from the same stream of tokens, a validation window could share almost all of its tokens with some training window. So `prepare_data.py` cuts the token stream once: the first 90% is training data, the last 10% is validation.

`tools/prepare_data.py`

```python
    # Contiguous split: the validation text is a separate stretch of the corpus, so no training
    # window overlaps a validation window.
    n_train = int(len(ids) * (1.0 - val_fraction))
    train, val = ids[:n_train], ids[n_train:]
    if len(train) < 2 or len(val) < 2:
        raise ValueError(f"text too short to split: {len(train)} train and {len(val)} val tokens")
```

Both sides share one vocabulary, built from the whole text, so a character that only appears near the end still has an id. The fraction is a flag (`--val-fraction`), and the script refuses an empty file, a text too short to give both splits a window, or a vocabulary larger than a uint16 can index.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Text file</strong><span>Any UTF-8 text</span></li>
<li class="step-1"><strong>Vocabulary</strong><span>Sorted distinct characters</span></li>
<li class="step-2"><strong>Encode</strong><span>One uint16 id per character</span></li>
<li class="step-2"><strong>Split</strong><span>First 90% train, last 10% validation</span></li>
<li class="step-3"><strong>Write</strong><span>train.bin, val.bin and meta.json</span></li>
</ol>
<figcaption class="diagram-caption">Data preparation runs once, in Python; training only reads the binary files.</figcaption>
</figure>

## A binary token file

The training program is C++, so the token files should be trivial to read from C++: no JSON, no pickle, no header. `train.bin` and `val.bin` are **raw arrays of uint16 ids**, two bytes per token, least significant byte first. The vocabulary and the token counts go to `meta.json`: the training program will read the vocabulary size from it to size the embedding and output layers, and the sampling program will use `itos` to turn ids back into characters.

Two bytes per token is enough for any character vocabulary up to 65,536 entries, and even GPT-2's BPE ids fit. The byte order is part of the format, not left to the machine: the Python writer swaps bytes on a big-endian host, and the C++ reader assembles each id from its two bytes explicitly.

`src/data.hpp`

```cpp
  if (bytes.size() % 2 != 0)
    throw std::runtime_error("token file size is not a multiple of 2 bytes: " + path);
  std::vector<uint16_t> tokens(bytes.size() / 2);
  for (size_t i = 0; i < tokens.size(); ++i)  // byte order fixed by the format, not the machine
    tokens[i] = static_cast<uint16_t>(bytes[2 * i] | (bytes[2 * i + 1] << 8));
  return tokens;
```

A few ids and the bytes they become on disk:

| Token id | **Byte 0** | **Byte 1** |
| --- | --- | --- |
| **3** | 03 | 00 |
| **256** | 00 | 01 |
| **65535** | FF | FF |

A file with an odd number of bytes cannot be a token file, so the loader rejects it instead of silently dropping the last byte.

<div class="callout callout-tip" markdown="1">
**Performance note.** The loader reads the whole file into memory, which is fine for corpora of a few hundred megabytes at most. A much larger dataset would be memory-mapped instead, so the operating system pages in only the windows being sampled.
</div>

## Sampling random batches

Training on next-token prediction needs pairs: an input sequence `x` and a target sequence `y` that is the same text **shifted by one token**. One window of T + 1 consecutive tokens gives both: `x` is its first T tokens and `y` its last T. Take the window starting at offset 2 of `hello world`, with T = 4:

| Position t | **x up to t** | **Target y[t]** |
| --- | --- | --- |
| **0** | `l` | `l` |
| **1** | `ll` | `o` |
| **2** | `llo` | space |
| **3** | `llo` + space | `w` |

That is **T training examples from one window**, one per position, each predicting the next character from everything before it. The causal attention mask (Day 18) is what lets a single forward pass learn from all of them at once.

A batch stacks B such windows into two (B, T) arrays, each window at a uniformly random offset. The sampler in `src/data.hpp` stores them row-major, so `x[b*T + t]` is token t of row b, the layout the embedding kernel will read tomorrow:

`src/data.hpp`

```cpp
    for (int b = 0; b < B_; ++b) {
      const int64_t o = uniform_index(num_offsets());
      batch.offsets[b] = o;
      for (int t = 0; t < T_; ++t) {
        batch.x[static_cast<size_t>(b) * T_ + t] = tokens_[o + t];
        batch.y[static_cast<size_t>(b) * T_ + t] = tokens_[o + t + 1];  // shifted by one
      }
    }
```

A corpus of N tokens has N − T valid offsets, from 0 to N − T − 1, because the window needs T + 1 tokens. Offsets come from a seeded SplitMix64 generator, so the same seed gives the same sequence of batches, which matters when you want to compare two versions of a kernel on identical data.

The index is drawn by rejection instead of a plain `r % n`, so every offset is exactly equally likely. Ids are widened to int32 on the way, and `DeviceBatch` copies `x` and `y` into two `DeviceBuffer<int32_t>` on the GPU.

<div class="callout callout-key" markdown="1">
**Key idea.** Random offsets, not consecutive chunks: consecutive batches come from unrelated parts of the text, so the training steps are not pulled the same way by one passage for many steps in a row.
</div>

## How it's tested

`tests/test_data.cu` builds synthetic corpora in which token i is a fixed formula of i, so every expected value is computed from the formula, independently of what the loader read from disk. Sizes are deliberately awkward: 10,007 tokens and (B, T) = (5, 33). `prepare_data.py --self-test` checks the Python side on a 1,003-character text with accents and a CJK character.

| Check | **Reference** | **Pass condition** |
| --- | --- | --- |
| **load/** | Bytes written one at a time, ids 255, 256, 65535 | Exact round trip; odd size and missing file throw |
| **batch/** | The corpus formula, 200 batches | x and y exact, y equals x shifted by one, offsets in range |
| **offsets/** | 42 valid offsets, 42,000 draws | All 42 reached; chi-square below 80 (df 41) |
| **seed/** and **edge/** | Same seed twice; exactly T + 1 tokens | Identical batches; one valid window; bad sizes throw |
| **device/** | The host batch | Bit-exact after upload and download |
| **Python self-test** | The input text | Decode of train + val equals input; 902 + 101 split |

There are no floating-point tolerances today: every check is exact, except the uniformity test, whose limit sits beyond the 99.9th percentile of a chi-square with 41 degrees of freedom. The seed is fixed, so the test gives the same answer every run.

## Run it yourself

The pipeline that ships this series has no GPU: the C++ code was **compiled and reviewed, but not yet run on a GPU**. Only the Python self-test, which needs no GPU, was run. In a fresh Colab or Kaggle notebook with a T4:

```bash
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/projects/minigpt-cuda
!python3 tools/prepare_data.py --self-test
!wget -q https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
!python3 tools/prepare_data.py input.txt --out-dir data
!cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
!ctest --test-dir build --output-on-failure
!./build/test_data
```

The self-test prints one `PASS` line per check and `ALL PASS`. The second `prepare_data.py` call prints the vocabulary size and the train and validation token counts for the Tiny Shakespeare text (any UTF-8 file works in its place).

`ctest` should report its four tests as passed, and `test_data` prints one line per check, including the chi-square value of the uniformity test, and ends with `ALL PASS`.

The code is on GitHub: [`tools/prepare_data.py`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/tools/prepare_data.py), [`src/data.hpp`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/src/data.hpp) and [`tests/test_data.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/tests/test_data.cu).

## Key takeaways

- Character-level: **one id per character**, sorted vocabulary for stable ids.
- Split **once, contiguously**: no window crosses into validation.
- Token files are **raw uint16, little-endian**: trivial to read from C++.
- One window of **T + 1 tokens** gives T next-token examples.
- Batches use **seeded, unbiased random offsets** for reproducible runs.

## Next

Day 5 writes the first model kernel: the token and position embedding forward pass, which turns each (B, T) batch of ids into a (B, T, C) array of vectors.
