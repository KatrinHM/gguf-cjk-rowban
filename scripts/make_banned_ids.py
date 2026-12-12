#!/usr/bin/env python3
"""Build a banned-token id list from a vocabulary.

Bans every token whose decoded text contains a CJK ideograph, kana, or
CJK/fullwidth punctuation. These ids are the rows zhban_apply.py replaces in
output.weight.

Two inputs:
  --gguf FILE          read tokenizer.ggml.tokens from a GGUF (first shard of
                       a split model). Byte-level vocabularies store raw bytes
                       reinterpreted through a lossy single-byte view; this
                       script recovers them heuristically (cp<0x100 identity,
                       cp>=0x100 -> cp-0x80). The recovered set is close to,
                       but not byte-identical with, the list we shipped and
                       tested: verify with --compare before you rely on it.
  --tokenizer-json F   read a Hugging Face tokenizer.json and apply the exact
                       byte-level decoder (bytes_to_unicode inverse), then
                       decode UTF-8. This is the reliable path for porting.

The set is deliberately BROAD: it kills Chinese and Japanese *output* as well
as leakage. If you need Japanese or Chinese answers, do not use this list --
use a curated Chinese-only list instead (see README, "Choosing your banned
set").

Usage:
  python3 make_banned_ids.py --gguf MODEL-00001-of-00003.gguf -o banned_ids.txt
  python3 make_banned_ids.py --tokenizer-json tokenizer.json -o banned_ids.txt
"""
import argparse
import json
import re
import sys

CJK = re.compile(
    "["
    "\u3000-\u303f"    # CJK symbols and punctuation
    "\u3040-\u30ff"    # hiragana + katakana
    "\u3200-\u33ff"    # enclosed / compatibility squares
    "\u3400-\u4dbf"    # CJK ext A
    "\u4e00-\u9fff"    # CJK unified ideographs
    "\ufe30-\ufe4f"    # CJK compatibility forms
    "\uff00-\uffef"    # halfwidth and fullwidth forms
    "\U00020000-\U0002a6df"  # CJK ext B
    "]"
)


def from_gguf(path):
    sys.path.insert(0, __import__("os").path.dirname(__file__))
    from gguf_meta import read_metadata
    meta = read_metadata(path)
    tokens = meta.get("tokenizer.ggml.tokens")
    if not tokens:
        sys.exit("tokenizer.ggml.tokens not found in metadata "
                 "(for split models, point at the FIRST shard)")
    return tokens


def from_tokenizer_json(path):
    d = json.load(open(path))
    vocab = d["model"]["vocab"]
    inv = {}  # bytes_to_unicode codepoint -> byte, exact HF decoder
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs.copy()
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    for b, c in zip(bs, cs):
        inv[chr(c)] = b
    tokens = [""] * (max(vocab.values()) + 1)
    for t, i in vocab.items():
        tokens[i] = t
    out = []
    for t in tokens:
        try:
            raw = bytes(inv[c] for c in t)
            out.append(raw.decode("utf-8", "replace"))
        except KeyError:
            out.append(t)
    return out


def recover_gguf(t):
    try:
        raw = bytes(ord(c) if ord(c) < 0x100 else ord(c) - 0x80 for c in t)
    except ValueError:
        return ""
    return raw.decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf")
    ap.add_argument("--tokenizer-json")
    ap.add_argument("-o", "--out", default="-")
    ap.add_argument("--compare", help="diff result against an existing id list")
    a = ap.parse_args()
    if bool(a.gguf) == bool(a.tokenizer_json):
        sys.exit("give exactly one of --gguf / --tokenizer-json")

    if a.gguf:
        raw_tokens = from_gguf(a.gguf)
        texts = [recover_gguf(t) for t in raw_tokens]
    else:
        texts = from_tokenizer_json(a.tokenizer_json)

    banned = sorted(i for i, t in enumerate(texts) if CJK.search(t))
    print(f"vocab {len(texts)} tokens, banned {len(banned)}", file=sys.stderr)

    text = "".join(f"{i}\n" for i in banned)
    if a.out == "-":
        sys.stdout.write(text)
    else:
        with open(a.out, "w") as f:
            f.write(text)
        print(f"wrote {a.out}", file=sys.stderr)

    if a.compare:
        other = sorted(int(x) for x in open(a.compare) if x.strip())
        bs, os_ = set(banned), set(other)
        print(f"compare {a.compare}: only-in-new {len(bs - os_)}, "
              f"only-in-existing {len(os_ - bs)}, equal: {bs == os_}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
