"""Benchmark candidate judge models on the 100-item Gate G3 human-labeled set.

Evaluates each judge on:
  - Overall agreement & Cohen's kappa vs human_correct (target: kappa >= 0.7)
  - Exact-match false rejection rate on the 30 exact_match items (target: < 10%)
  - Non-EM agreement, false-accept rate, false-reject rate
  - Breakdown by answerer (qwen3:8b vs gemma3:4b) and speed (sec/item)
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, "D:/sp")
from text_baseline import chat, ensure_model, judge_prompt, parse_yes_no  # noqa: E402


def eval_judge(model: str, df: pd.DataFrame, prompt_template: str | None = None) -> tuple[pd.DataFrame, dict]:
    ensure_model(model)
    t0 = time.time()
    preds = []
    raws = []
    for i, r in enumerate(df.itertuples()):
        if prompt_template is None:
            p = judge_prompt(r.question, r.reference, r.candidate)
        else:
            p = (
                prompt_template.replace("{prompt}", str(r.question))
                .replace("{reference}", str(r.reference))
                .replace("{response}", str(r.candidate))
            )
        raw = chat(model, p, 8)
        raws.append(raw)
        preds.append(parse_yes_no(raw))
        if (i + 1) % 25 == 0 or (i + 1) == len(df):
            print(f"[{model}] {i + 1}/{len(df)} ({time.time() - t0:.1f}s)")

    elapsed = time.time() - t0
    sub = df.copy()
    sub["judge"] = model
    sub["pred"] = preds
    sub["raw"] = raws

    hc = sub["human_correct"]
    pr = sub["pred"]
    acc = float((hc == pr).mean())
    kappa = float(cohen_kappa_score(hc, pr))

    em = sub[sub["stratum"] == "exact_match"]
    em_fr = float(((em["human_correct"] == 1) & (em["pred"] == 0)).sum()) / max(int((em["human_correct"] == 1).sum()), 1)

    non_em = sub[sub["stratum"] != "exact_match"]
    non_em_acc = float((non_em["human_correct"] == non_em["pred"]).mean())
    non_em_kappa = float(cohen_kappa_score(non_em["human_correct"], non_em["pred"]))

    fa = float(((hc == 0) & (pr == 1)).sum()) / max(int((hc == 0).sum()), 1)
    fr = float(((hc == 1) & (pr == 0)).sum()) / max(int((hc == 1).sum()), 1)

    by_ans = {}
    for ans_name, g in sub.groupby("answerer"):
        by_ans[f"kappa_{ans_name}"] = round(float(cohen_kappa_score(g["human_correct"], g["pred"])), 3)

    summary = {
        "judge": model,
        "acc": round(acc, 3),
        "kappa": round(kappa, 3),
        "em_false_rej": round(em_fr, 3),
        "non_em_acc": round(non_em_acc, 3),
        "non_em_kappa": round(non_em_kappa, 3),
        "false_accept": round(fa, 3),
        "false_reject": round(fr, 3),
        "sec_total": round(elapsed, 1),
        **by_ans,
    }
    return sub, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--prompt-file", default=None)
    parser.add_argument("--tag", default="base")
    args = parser.parse_args()

    gold = pd.read_csv("D:/sp/outputs/g3_pilot_100_gold.csv")
    key = pd.read_csv("D:/sp/outputs/g3_pilot_100_key.csv")
    df = gold.merge(key[["item_id", "answerer", "stratum", "exact_match"]], on="item_id")

    tmpl = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else None

    all_preds = []
    summaries = []
    for m in args.models:
        sub, st = eval_judge(m, df, prompt_template=tmpl)
        all_preds.append(sub)
        summaries.append(st)

    out_preds = Path(f"D:/sp/outputs/g3_eval_{args.tag}.csv")
    pd.concat(all_preds, ignore_index=True).to_csv(out_preds, index=False)
    sum_df = pd.DataFrame(summaries)
    print("\n=== Gate G3 Judge Comparison ===")
    print(sum_df.to_string(index=False))
    print(f"\nSaved predictions to {out_preds}")


if __name__ == "__main__":
    main()
