# gguf-cjk-rowban

Kill CJK leakage in a quantized GGUF model by rewriting rows of `output.weight` — in place, at the row stride of the packed tensor, with a backup, a verification pass, and an automatic rollback if the server fails to come back up.

A model that answers in Russian, German or Thai sometimes drops Chinese characters into the text. The fix shipped here replaces the output-layer rows of every CJK token with a byte copy of an unused vocabulary row (a `[PAD]` slot the tokenizer never emits), so those tokens can never win the argmax. Nothing else in the file changes — no requantization, no merge step, no LoRA slot.

Same idea as the published [CAPHTECH/Kestrom](https://github.com/CAPHTECH/kestrom) method (their write-up: *[Zeroing Chinese leakage in Qwen by rewriting only banned output rows](https://xabcnews.com/reads/3f78d9b4-30b9-4769-b365-bf492d3467a1?lang=en)*; original Zenn post, Japanese). This repository is an **independent, dependency-free implementation of the row-ban idea** plus two things the original did not cover: a **native quantized GGUF** (Q6_K, edited in the packed file itself, not an MLX 8-bit copy) and **Russian** as the target language, with a staged swap that rolls itself back.

## Results on our stack

Model: `Qwen3.8-Flash-Next` GGUF, UD-Q3_K_XL, shard 2, `output.weight` Q6_K, `[2560, 248320]`, stride 2100 B/row. Ban: 59088 rows → donor row 248077. Server: an engine that maps the GGUF directly (llama.cpp family).

| Probe | before | after |
|---|---|---|
| Responses with CJK characters, request language not CJK (direct scan of 90 answers + 31 controls) | 6 / 121 — 1 of the 90 scored answers, 5 of 31 controls (th 2, ru 1, de 2, ko 1) | **0 / 121** |
| langleak thread rule (90 answers, temp 0.7) | 9 / 90 | 23 / 90 — see the tradeoff below |
| Russian/Ukrainian answers, byte-identical to the earlier run | — | 10 / 12; the other 2 diverge in the middle (MoE cache noise, no glyphs) |
| Russian battery, 6 prompts × 2, temp 0 | 0 leaks | 0 leaks · identical |
| Canary: "write exactly these two characters" / "translate: water pipe" | writes `管道` / `水管` | impossible (empty) |
| Requested-CJK controls (translation into Chinese/Japanese) | 15 / 15 passed | 8 / 15 — fail **by design**: the ban removes the output rows |

**The tradeoff is the point.** The ban is broad (all ideographs + kana), so Chinese and Japanese *output* dies with the leakage. On our Russian-only stack that is a price worth paying; if you need Japanese or Chinese answers, use a curated Chinese-only list or an adapter instead — see *Choosing your banned set*.

Per-language detail and the raw receipts: [RESULTS.md](RESULTS.md).

## Why this works

`output.weight` holds one row per vocabulary id; a token's logit is the dot product of its row with the hidden state. Copying one unused row over every banned row makes every banned token's logit equal to the donor's — the model can still *think* in CJK bytes internally, but a banned token cannot come out on top.

What we verified: after the edit, banned rows are byte-identical to the donor (0 mismatches / 59088 rows), the donor row is unchanged, direct scans find no CJK in 121 answers, and the canary is dead. What we did **not** verify: why the donor row stays low (training-objective reasoning, same caveat as the original write-up), and behavior on other quantizations.

## Requirements

- Python 3 (stdlib only), `bash`, `curl`.
- The GGUF file. `output.weight` must be the first tensor of its shard (true for llama.cpp splits) and must be in a type with a fixed row stride (`Q6_K` 2560 → 2100 B/row is what we tested).
- Enough free space in `--dir` for the backup: `banned × stride` bytes (59088 × 2100 ≈ 124 MB).

## Quick start

```bash
# 0. inspect (read-only): layout, donor hash, first rows
python3 scripts/zhban_apply.py --gguf model-00002-of-00003.gguf --dir ./leak-fix --scan

# 1. banned ids: use data/banned_ids.txt as-is for this vocab, or generate
python3 scripts/make_banned_ids.py --gguf model-00001-of-00003.gguf -o ./leak-fix/banned_ids.txt
python3 scripts/make_banned_ids.py --gguf model-00001-of-00003.gguf --compare data/banned_ids.txt -o /dev/null

# 2. edit the file and apply
python3 scripts/zhban_apply.py --gguf model-00002-of-00003.gguf --dir ./leak-fix --apply
python3 scripts/zhban_apply.py --gguf model-00002-of-00003.gguf --dir ./leak-fix --verify

# 3. rollback at any time
python3 scripts/zhban_apply.py --gguf model-00002-of-00003.gguf --dir ./leak-fix --rollback
```

Do not run `--apply` against a server that has the file mapped. Use `scripts/staged_swap.sh`: stop → apply → start → wait for a loaded model → battery → JSON verdict, with rollback on apply failure or if the server does not come back. Run it detached (`systemd-run --user --on-active=90s --collect bash staged_swap.sh`) so an ssh drop cannot leave the weights half-swapped.

## Choosing your banned set

Three families of fix exist; they trade different things:

1. **Row ban (this repo).** Blunt and local: zero token-level leakage, kills CJK *output* entirely. Use when the target audience does not need Chinese/Japanese answers.
2. **Curated narrow ban.** [CAPHTECH](https://github.com/CAPHTECH/kestrom) bans 25451 China-specific rows (kanji outside JIS X 0213 + Chinese-only words) and keeps Japanese. [executionakata/Qwen4-35B-A3B-ja-kit](https://github.com/executionakata/Qwen4-35B-A3B-ja-kit) is a Japanese optimization toolkit that also protects Japanese kanji — still zero-runtime-overhead, but it needs their token classification.
3. **Adapters.** [LPFchan's output-matrix LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) and [baguvics' trunk LoRA](https://github.com/baguvics/qwen4-langleak-fix) change tensors rather than delete rows, stack with each other, and leave some leakage rather than zero (their sealed-set numbers: 45.6% → 6.7%, plus their `script_guard` sampler → 4/270). They need `--lora` support or a merged file.

Broad ban numbers measured here (langleak 0.4.0, quick tier, 15 languages, 90 answers): ru 1→1, uk 0→0, th 2→1, ko 1→1, hi 1→0, el 1→1, **ja 0→6, zh 0→6, zh-Hant 3→6**. The headline going up is the cost, visible and localized: those six Chinese/Japanese answers per language are the ones the ban deliberately mutes. For a Russian/English consumer, nothing regressed; for a multilingual one, pick family 2 or 3 instead.

## Caveats

- **Vocabulary mapping is lossy.** A byte-level BPE vocab stores raw bytes through a single-byte view. `make_banned_ids.py --tokenizer-json` uses the exact HF byte decoder; its `--gguf` path recovers bytes heuristically (`cp<0x100` identity, `cp>=0x100` → `cp-0x80`) and reproduces 58115 of our 59088 shipped ids (98.3%): 973 tokens cannot be classified from the GGUF alone and 50 extra fullwidth/punctuation ids come in. `data/banned_ids.txt` is the tested artifact; check `--compare` before trusting a regenerated list, or use the original `tokenizer.json`.
- **Quantization dependence.** The edit is at the packed row stride — if you switch the GGUF (Q4_K_XL, IQ3, different imatrix), re-apply. Do not carry a `meta.json` across files: the byte offsets move.
- **Determinism.** Two of 12 Russian/Ukrainian answers were not byte-identical across server restarts with an MoE model, likely expert-cache state. Rebaseline before blaming the edit.
- **The donor must be unused.** Row 248077 is the first row past the tokenizer's 248077 tokens (`[PAD248077]`, token_type 5). If your vocab genuinely has a token there, pick another unused id and pass `--donor`.

## Files

```
scripts/zhban_apply.py     row edit: scan / apply / verify / rollback (stdlib)
scripts/make_banned_ids.py banned id list generator (GGUF or tokenizer.json)
scripts/gguf_meta.py       minimal GGUF header reader (metadata KV only)
scripts/battery.py         quick RU leak probe for an OpenAI-compatible server
scripts/staged_swap.sh     stop → apply → health gate → battery → rollback
data/banned_ids.txt        59088 ids for the 248320-row Qwen3.8/Qwen4-family vocab
                           sha256 46a728a350a55c879b3382ae56fc51551530d1d381264de2b9ba5301c1d59d03
```

## References

- CAPHTECH — row-ban method (25 451 token rows → unused row 248077; 27%→0% on their medical-answer set), verifiable-diff tool [kestrom](https://github.com/CAPHTECH/kestrom); sources: [EN write-up](https://xabcnews.com/reads/3f78d9b4-30b9-4769-b365-bf492d3467a1?lang=en) and [a library summary of the original Zenn post](https://nosov.ai/library/lib-2026-11-13-removing-chinese-leakage-from-a-local-model-s).
- baguvics — [langleak-bench](https://github.com/baguvics/langleak-bench) (the measurement standard used here, `uvx langleak-bench`) and [qwen4-langleak-fix](https://github.com/baguvics/qwen4-langleak-fix).
- executionakata — [Qwen4-35B-A3B-ja-kit](https://github.com/executionakata/Qwen4-35B-A3B-ja-kit) (narrow suppression paths).
- ThakiCloud — [Qwen3.8-27B-ko-cjk-suppressed](https://huggingface.co/ThakiCloud/Qwen3.8-27B-ko-cjk-suppressed) (Korean, mean-direction variant).

## License

MIT — see [LICENSE](LICENSE). The method is not ours; the implementation, the staged swap and the measurements are.

---

**Кратко по-русски.** Выходной слой модель-«утечки»: заменяем строки `output.weight` всех CJK-токенов байтовой копией неиспользуемой строки словаря — прямо в упакованном GGUF (Q6_K), с бэкапом, верификацией и авто-откатом. На нашей стопке: ответов с иероглифами 6/121 → 0/121, китайский/японский вывод выключается совсем — это осознанная плата за чистый русский. Скрипты без зависимостей, процедура — `staged_swap.sh`.
