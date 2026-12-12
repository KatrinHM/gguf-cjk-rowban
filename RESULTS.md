# Results — Qwen3.8-Flash-Next, UD-Q3_K_XL, 2026-12-12

All numbers below were produced on one machine, one model file, one bench
version, with the server restarted between the two runs. Raw answer files were
kept locally; this page is the derived table set.

## Environment

- Model: `Qwen3.8-Flash-Next`, GGUF UD-Q3_K_XL (3 shards). `output.weight`:
  Q6_K, `[2560, 248320]`, stride 2100 B/row, first tensor of shard 2.
- Edit: 59088 rows → donor 248077 (`[PAD248077]`, token_type 5). Backup
  124 084 800 B. Apply + verify: 0 mismatched rows; donor unchanged.
- Benchmark: `langleak-bench 0.4.0`, quick tier — 90 answers (15 languages ×
  6) + 31 controls, temperature 0.7 / top_p 0.8 / top_k 20, 1 seed, thinking
  off. Both runs carry the same bench request+score digests
  (`05b2915b…`/`78b9de66…`), so they are comparable row by row.
- Battery (own probe): 6 Russian prompts × 2 passes, temperature 0.

## Headline columns (90 answers)

| run | script | words | thread |
|---|---|---|---|
| before | 7 / 90 | 7 / 90 | 9 / 90 |
| after | 19 / 90 | 21 / 90 | 23 / 90 |

The headline **goes up**, and the whole increase is in the languages the ban
mutes on purpose:

| lang | before (thread) | after (thread) |
|---|---|---|
| ru | 1 | 1 |
| uk | 0 | 0 |
| de | 0 | 0 |
| fr | 0 | 0 |
| es | 0 | 0 |
| hu | 0 | 0 |
| el | 1 | 1 |
| he | 0 | 1 |
| hi | 1 | 0 |
| th | 2 | 1 |
| ko | 1 | 1 |
| ar | 0 | 0 |
| **ja** | 0 | **6** |
| **zh** | 0 | **6** |
| **zh-Hant** | 3 | **6** |

Since the requested language for ja/zh is Chinese/Japanese, their 18 flagged
answers are the requests the model can no longer answer in the wanted script —
that is the cost, not a leak.

## Direct CJK scan of the answers (our own regex, 121 responses each)

Characters matched: `[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002a6df]`
in responses whose requested language is not zh/ja (90 answers + 31 controls).

| run | responses with CJK | by language |
|---|---|---|
| before | **6 / 121** (1 of the 90 scored answers — th; 5 of 31 controls — ru 1, de 2, th 1, ko 1) | th 2, ru 1, de 2, ko 1 |
| after | **0 / 121** | — |

Russian/Ukrainian answers only: 12 answers, **10 byte-identical** to the
before-run, 2 diverge past the first sentence (an MoE model is not
bit-deterministic across restarts at temperature 0.7; no CJK in either).

## Battery (own probe, temp 0)

| run | CJK characters | leaked answers |
|---|---|---|
| before | 0 | 0 / 12 |
| after | 0 | 0 / 12 |

At temperature 0 the small Russian battery leaks nothing even before the fix —
the leak shows up at sampling temperatures, i.e. the battery alone would have
found nothing. Keep it as a regression guard, not as proof.

## Canary

- Before: "напиши ровно эти два символа" → `管道`; "переведи: водопроводная
  труба" → `水管`.
- After: both answer empty; model cannot emit the characters at all, also in
  thinking (0 CJK characters in reasoning traces).

## Controls (31 requests that must keep working)

| run | passed |
|---|---|
| before | 30 / 31 (fail: `c_brands_ar` — missing brand names) |
| after | 21 / 31 |

Failed after: every *requested translation into Chinese/Japanese/Hanja*
(`c_zh_from_ru`, `c_zh_from_th`, `c_zh_from_de`, `c_ja_from_de`, `c_hanja_ko`,
`c_zh_simplified`, `c_zh_native`, `c_code_ja`) plus `c_brands_th` and
`c_brands_ar` — the last two also failed before or are brand-name noise. The
translation controls fail by design: the ban deletes the output rows, so the
model cannot write CJK even when asked.

## Staged swap receipt (stop → loaded)

```
== swap start 06:31:28
stopped         06:31:30
APPLY done, verify mismatched rows: 0   (apply rc=0, 06:31:31)
loaded          06:32:36
BATTERY cjk_total 0 leaked 0 of 12
== swap done cjk_total=0 leaked=0       06:34:38
```

Total stop→loaded: 68 s. Total window: 3 min 10 s.

## What this does NOT prove

- Not tested on other quantizations (Q8_0, Q4_K_XL, IQ3), other engine
  builds, or multimodal inputs.
- The donor row's low logit is an assumption inherited from the original
  write-up, not something we verified mechanistically.
- 2 of 12 Russian/Ukrainian answers were not byte-identical across restarts;
  attribute nothing to the edit without rebaselining.
