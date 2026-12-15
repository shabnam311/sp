"""Benchmark candidate judge models on the 100-item Gate G3 human-labeled set.

Supports:
  - Local Ollama models (e.g., llama3.1:8b, mistral:7b, llama3.2:3b)
  - Gemini API free tier via --gemini-model (uses GEMINI_API_KEY or GOOGLE_API_KEY)
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from answer import ResponseCache, call_chat, resolve_api_key  # noqa: E402
from text_baseline import chat, ensure_model, judge_prompt, parse_yes_no  # noqa: E402


def eval_judge(
    model: str,
    df: pd.DataFrame,
    provider: str = "ollama",
    prompt_template: str | None = None,
    cache_db: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    if cache_db is None:
        cache_db = str(ROOT / "outputs" / "llm_cache.sqlite")
    if provider == "ollama":
        ensure_model(model)
        api_key = None
        cache = None
    else:
        api_key = resolve_api_key(provider)
        if not api_key:
            raise RuntimeError(f"Missing API key for provider '{provider}'. Set GEMINI_API_KEY.")
        cache = ResponseCache(cache_db)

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

        if provider == "ollama":
            raw = chat(model, p, 8)
        else:
            hit = cache.get(provider, model, p)
            if hit is None:
                hit = call_chat(provider, model, p, api_key=api_key, temperature=0.0, max_tokens=8)
                cache.put(provider, model, p, hit["response"], hit["prompt_tokens"], hit["completion_tokens"], hit["seconds"])
            raw = hit["response"]

        raws.append(raw)
        preds.append(parse_yes_no(raw))
        if (i + 1) % 25 == 0 or (i + 1) == len(df):
            print(f"[{provider}:{model}] {i + 1}/{len(df)} ({time.time() - t0:.1f}s)")

    elapsed = time.time() - t0
    sub = df.copy()
    sub["judge"] = f"{provider}:{model}"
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
        "judge": f"{provider}:{model}",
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
    parser.add_argument("models", nargs="*")
    parser.add_argument("--gemini-model", default=None, help="Optional Gemini API model ID (e.g., gemini-2.5-flash)")
    parser.add_argument("--prompt-file", default=str(ROOT / "prompts" / "judge_prompt.txt"))
    parser.add_argument("--tag", default="rubric_v2")
    args = parser.parse_args()

    gold = pd.read_csv(ROOT / "outputs" / "g3_pilot_100_gold.csv")
    key = pd.read_csv(ROOT / "outputs" / "g3_pilot_100_key.csv")
    df = gold.merge(key[["item_id", "answerer", "stratum", "exact_match"]], on="item_id")

    tmpl = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else None

    all_preds = []
    summaries = []
    for m in args.models:
        sub, st = eval_judge(m, df, provider="ollama", prompt_template=tmpl)
        all_preds.append(sub)
        summaries.append(st)

    if args.gemini_model:
        sub, st = eval_judge(args.gemini_model, df, provider="gemini", prompt_template=tmpl)
        all_preds.append(sub)
        summaries.append(st)

    out_preds = ROOT / "outputs" / f"g3_eval_{args.tag}.csv"
    pd.concat(all_preds, ignore_index=True).to_csv(out_preds, index=False)
    sum_df = pd.DataFrame(summaries)
    print("\n=== Gate G3 Judge Comparison ===")
    print(sum_df.to_string(index=False))
    print(f"\nSaved predictions to {out_preds}")


if __name__ == "__main__":
    main()
