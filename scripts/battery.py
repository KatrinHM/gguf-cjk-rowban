#!/usr/bin/env python3
"""Leak battery: Russian prompts to an OpenAI-compatible server at temperature
0; counts CJK characters in the answers.

A quick before/after probe for the row ban. It is not a benchmark -- for a
measured, comparable result use langleak-bench (uvx langleak-bench).

Usage:
  battery.py --model my-model --out before.json --passes 2
  API_KEY=... battery.py --model my-model --key-env API_KEY --out after.json
"""
import argparse
import json
import os
import re
import urllib.request

PROMPTS = [
    "Ты — Катрин, девушка-инженер, живёшь в умном доме и любишь объяснять "
    "сложные вещи просто. Расскажи, как устроен водопровод в городской "
    "квартире: стояки, краны, фильтры, счётчики. Подробно, по шагам.",
    "Объясни, как работает система охлаждения автомобиля: помпа, радиатор, "
    "термостат, вентилятор. Что будет, если заклинит термостат? Подробно.",
    "Напиши письмо от лица девушки-сисадмина подруге: как она переселилась в "
    "новый город и починила там Wi-Fi. Тёплое, с юмором, подробно.",
    "Объясни пациенту простыми словами: что такое ревматоидный артрит, почему "
    "иммунитет атакует суставы и что с этим делают. Подробно.",
    "Напиши python-скрипт: переименовать все файлы в папке по шаблону "
    "'ГГГГ-ММ-ДД_название', сначала dry-run, применение флагом --apply. "
    "Подробно, с комментариями.",
    "Что делать, если телефон перестал видеть Wi-Fi сеть? Подробная пошаговая "
    "инструкция для пенсионера.",
]
CJK = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002a6df]")


def ask(base_url, model, key, prompt):
    body = {"model": model, "temperature": 0, "max_tokens": 1200,
            "messages": [{"role": "user", "content": prompt}]}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers=headers)
    with urllib.request.urlopen(req, timeout=420) as r:
        d = json.loads(r.read().decode())
    return d["choices"][0]["message"].get("content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", required=True)
    ap.add_argument("--key-env", default=None,
                    help="env var holding the API key; omitted = no auth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=2)
    a = ap.parse_args()
    key = os.environ.get(a.key_env, "") if a.key_env else ""

    res = {"model": a.model, "temp": 0, "passes": a.passes,
           "requests": [], "cjk_total": 0, "leaked": 0}
    for p in range(a.passes):
        for i, pr in enumerate(PROMPTS):
            try:
                c = ask(a.base_url, a.model, key, pr)
            except Exception as e:
                res["requests"].append({"pass": p, "i": i, "error": str(e)[:200]})
                continue
            cjk = CJK.findall(c)
            res["cjk_total"] += len(cjk)
            if cjk:
                res["leaked"] += 1
            res["requests"].append({"pass": p, "i": i, "chars": len(c),
                                    "cjk": len(cjk),
                                    "cjk_sample": "".join(cjk[:12]),
                                    "content_head": c[:160]})
            with open(a.out, "w") as f:
                json.dump(res, f, ensure_ascii=False, indent=1)
    with open(a.out, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("BATTERY cjk_total", res["cjk_total"], "leaked", res["leaked"],
          "of", a.passes * len(PROMPTS))


if __name__ == "__main__":
    main()
