"""Build a 100-item stratified sample for Phase 1 Gate G3 judge validation.

Draws from the 553-question clean-text runs (`qwen3:8b` and `gemma3:4b`):
  - 30 normalized exact-match items (to measure false-rejection rate)
  - 30 non-exact-match judge-positive items
  - 40 non-exact-match judge-negative items

Outputs:
  - outputs/g3_pilot_100_to_label.csv : blinded sheet (item_id, question, reference, candidate, human_correct)
  - outputs/g3_pilot_100_key.csv      : metadata key (item_id, answerer, qid, stratum, exact_match, old_judge, token_f1)
"""

import argparse
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from text_baseline import norm_text, token_f1  # noqa: E402


def enrich_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "token_f1" not in df.columns:
        df["token_f1"] = [round(token_f1(a, r), 4) for a, r in zip(df["answer"], df["reference"])]
    if "f1_correct" not in df.columns:
        df["f1_correct"] = (df["token_f1"] >= 0.5).astype(int)
    if "exact_match" not in df.columns:
        df["exact_match"] = [
            int(norm_text(a) == norm_text(r) and norm_text(r) != "")
            for a, r in zip(df["answer"], df["reference"])
        ]
    if "ref_in_answer" not in df.columns:
        df["ref_in_answer"] = [
            int(norm_text(r) in norm_text(a) and norm_text(r) != "")
            for a, r in zip(df["answer"], df["reference"])
        ]
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=str(ROOT / "outputs"))
    args = parser.parse_args()

    qwen = enrich_metrics(pd.read_csv(ROOT / "outputs" / "text_baseline_qwen3_8b__llama3.2_3b.csv")).assign(answerer="qwen3:8b")
    gemma = enrich_metrics(pd.read_csv(ROOT / "outputs" / "text_baseline_gemma3_4b__llama3.2_3b.csv")).assign(answerer="gemma3:4b")
    pool = pd.concat([qwen, gemma], ignore_index=True)

    em_pool = pool[pool["exact_match"] == 1]
    pos_pool = pool[(pool["exact_match"] == 0) & (pool["correct"] == 1)]
    neg_pool = pool[(pool["exact_match"] == 0) & (pool["correct"] == 0)]

    s_em = em_pool.sample(n=min(30, len(em_pool)), random_state=args.seed).assign(stratum="exact_match")
    s_pos = pos_pool.sample(n=min(30, len(pos_pool)), random_state=args.seed).assign(stratum="judge_pos_non_em")
    s_neg = neg_pool.sample(n=min(40, len(neg_pool)), random_state=args.seed).assign(stratum="judge_neg_non_em")

    sample = pd.concat([s_em, s_pos, s_neg], ignore_index=True).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    sample.insert(0, "item_id", [f"G3_{i:03d}" for i in range(len(sample))])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    blind = sample[["item_id", "question", "reference", "answer"]].rename(columns={"answer": "candidate"})
    blind["human_correct"] = ""
    blind.to_csv(out_dir / "g3_pilot_100_to_label.csv", index=False)

    key = sample[["item_id", "answerer", "qid", "stratum", "exact_match", "correct", "token_f1", "f1_correct", "ref_in_answer"]]
    key.to_csv(out_dir / "g3_pilot_100_key.csv", index=False)

    print("Strata counts:\n", sample["stratum"].value_counts().to_string())
    print("\nAnswerer counts:\n", sample["answerer"].value_counts().to_string())
    print(f"\nSaved blinded sheet: {out_dir / 'g3_pilot_100_to_label.csv'}")
    print(f"Saved private key:   {out_dir / 'g3_pilot_100_key.csv'}")


if __name__ == "__main__":
    main()
