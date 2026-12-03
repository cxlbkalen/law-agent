# -*- coding: utf-8 -*-
"""检索质量评测：命中率（top-k 里是否出现期望法规）。"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from search import search  # noqa: E402


def hit(hits, expects):
    for h in hits:
        for e in expects:
            if e in h["title"] or e in h["text"]:
                return True, h
    return False, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--exclude-invalid", action="store_true")
    ap.add_argument("--file", default=os.path.join(HERE, "eval_questions.jsonl"))
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(args.file, encoding="utf-8") if l.strip()]
    print(f"评测 {len(qs)} 个问题，top-{args.k}\n" + "─" * 76)
    ok1 = okk = 0
    misses = []
    for q in qs:
        hits = search(q["q"], top=args.k, exclude_invalid=args.exclude_invalid)
        good, first = hit(hits, q["expect"])
        rank = next((i for i, h in enumerate(hits, 1)
                     if any(e in h["title"] or e in h["text"] for e in q["expect"])), None)
        ok1 += 1 if rank == 1 else 0
        okk += 1 if good else 0
        flag = "✓" if rank and rank <= 3 else ("○" if good else "✗")
        print(f"{flag} {q['q'][:32]:34} 命中位置 {rank or '-'}  "
              f"首条《{hits[0]['title'][:20]}》")
        if not good:
            misses.append((q, [h["title"] for h in hits[:3]]))
    print("─" * 76)
    print(f"Top-1 准确 {ok1}/{len(qs)} = {ok1/len(qs)*100:.0f}%")
    print(f"Top-{args.k} 命中 {okk}/{len(qs)} = {okk/len(qs)*100:.0f}%")
    for q, got in misses:
        print(f"\n✗ {q['q']}\n   期望 {q['expect']} | 实际 {got}")


if __name__ == "__main__":
    main()
