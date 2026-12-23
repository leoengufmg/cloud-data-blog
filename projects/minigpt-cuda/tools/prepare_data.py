#!/usr/bin/env python3
"""Character-level data preparation for minigpt.cu.

Reads any UTF-8 text file and writes, into --out-dir:
  train.bin   first (1 - val_fraction) of the tokens, uint16 little-endian, no header
  val.bin     the remaining tokens, same format
  meta.json   vocabulary (itos: list of characters, index = token id) and counts

Usage:
  python3 tools/prepare_data.py input.txt --out-dir data
  python3 tools/prepare_data.py --self-test      # checks the script on a synthetic corpus
Standard library only.
"""
import argparse
import json
import os
import sys
import tempfile
from array import array

MAX_VOCAB = 65536  # token ids are stored as uint16


def build_vocab(text):
    """Sorted list of the distinct characters (Unicode code points) in text."""
    return sorted(set(text))


def encode(text, stoi):
    return [stoi[ch] for ch in text]


def decode(ids, itos):
    return "".join(itos[i] for i in ids)


def write_tokens(path, ids):
    """Writes ids as raw uint16 little-endian, whatever the machine's byte order."""
    buf = array("H", ids)
    if sys.byteorder != "little":
        buf.byteswap()
    with open(path, "wb") as f:
        buf.tofile(f)


def read_tokens(path):
    buf = array("H")
    with open(path, "rb") as f:
        buf.frombytes(f.read())
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tolist()


def prepare(text, out_dir, val_fraction=0.1, source="<text>"):
    """Tokenizes text, splits it, writes train.bin/val.bin/meta.json. Returns the meta dict."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be strictly between 0 and 1")
    if not text:
        raise ValueError("input text is empty")
    itos = build_vocab(text)
    if len(itos) > MAX_VOCAB:
        raise ValueError(f"vocabulary has {len(itos)} characters; uint16 allows {MAX_VOCAB}")
    stoi = {ch: i for i, ch in enumerate(itos)}
    ids = encode(text, stoi)
    # Contiguous split: the validation text is a separate stretch of the corpus, so no training
    # window overlaps a validation window.
    n_train = int(len(ids) * (1.0 - val_fraction))
    train, val = ids[:n_train], ids[n_train:]
    if len(train) < 2 or len(val) < 2:
        raise ValueError(f"text too short to split: {len(train)} train and {len(val)} val tokens")
    os.makedirs(out_dir, exist_ok=True)
    write_tokens(os.path.join(out_dir, "train.bin"), train)
    write_tokens(os.path.join(out_dir, "val.bin"), val)
    meta = {
        "tokenizer": "char",
        "dtype": "uint16",
        "byte_order": "little",
        "vocab_size": len(itos),
        "itos": itos,
        "train_tokens": len(train),
        "val_tokens": len(val),
        "val_fraction": val_fraction,
        "source": source,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return meta


def self_test():
    """Runs prepare() on a synthetic corpus and checks every output. Prints PASS/FAIL lines."""
    ok = True

    def check(cond, name):
        nonlocal ok
        print(f"{name:<28} {'PASS' if cond else 'FAIL'}")
        ok &= bool(cond)

    # Synthetic corpus: repeated lines with ASCII, accents, a CJK character and a newline,
    # 1003 characters in total so the 90/10 split does not fall on a round number.
    line = "the quick brown fox, ñandú y café 中\n"
    text = (line * 40)[:1003]
    with tempfile.TemporaryDirectory() as d:
        meta = prepare(text, d, val_fraction=0.1, source="synthetic")
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
            meta_disk = json.load(f)
        itos = meta_disk["itos"]
        train = read_tokens(os.path.join(d, "train.bin"))
        val = read_tokens(os.path.join(d, "val.bin"))
        size_train = os.path.getsize(os.path.join(d, "train.bin"))
        check(meta_disk == meta, "meta/round trip")
        check(meta["vocab_size"] == len(set(text)), "meta/vocab size")
        check(itos == sorted(itos) and len(set(itos)) == len(itos), "meta/vocab sorted unique")
        check(len(train) == 902 and len(val) == 101, "split/sizes 902+101")
        check(size_train == 2 * len(train), "file/2 bytes per token")
        check(decode(train + val, itos) == text, "file/decode equals input")
        check(max(train + val) < meta["vocab_size"], "file/ids below vocab")
        with open(os.path.join(d, "train.bin"), "rb") as f:
            first = f.read(2)
        check(first == itos.index(text[0]).to_bytes(2, "little"), "file/little-endian")

    for bad_text, bad_frac, name in [("", 0.1, "error/empty text"),
                                     ("abc", 0.1, "error/too short"),
                                     ("abcdef" * 10, 1.0, "error/bad fraction")]:
        with tempfile.TemporaryDirectory() as d:
            try:
                prepare(bad_text, d, val_fraction=bad_frac)
                check(False, name)
            except ValueError:
                check(True, name)

    print("ALL PASS" if ok else "SOME TESTS FAILED")
    return ok


def main():
    p = argparse.ArgumentParser(description="Char-level tokenization into train.bin/val.bin/meta.json")
    p.add_argument("input", nargs="?", help="UTF-8 text file")
    p.add_argument("--out-dir", default="data", help="output directory (default: data)")
    p.add_argument("--val-fraction", type=float, default=0.1, help="share of tokens for validation")
    p.add_argument("--self-test", action="store_true", help="check the script on a synthetic corpus")
    args = p.parse_args()
    if args.self_test:
        sys.exit(0 if self_test() else 1)
    if not args.input:
        p.error("an input file is required (or --self-test)")
    try:
        # newline="" keeps the text exactly as stored, including Windows line endings.
        with open(args.input, encoding="utf-8", newline="") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError) as e:
        sys.exit(f"error: cannot read {args.input} as UTF-8 text: {e}")
    try:
        meta = prepare(text, args.out_dir, args.val_fraction, source=os.path.basename(args.input))
    except ValueError as e:
        sys.exit(f"error: {e}")
    print(f"vocab_size={meta['vocab_size']} train_tokens={meta['train_tokens']} "
          f"val_tokens={meta['val_tokens']} -> {args.out_dir}/")


if __name__ == "__main__":
    main()
