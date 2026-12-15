"""Day 3 & Phase 3 Judge runner (API judge, local Ollama judge, and token-F1 baseline).

Uses the exact VoiceBench SD-QA Yes/No judge prompt (`prompts/judge_prompt.txt`)
and caches every LLM call in SQLite.
"""

import argparse
import re
import string
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from answer import PROVIDERS, ResponseCache, call_chat, resolve_api_key


_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_squad_str(text: str) -> str:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def normalize_squad(text: str) -> list[str]:
    return normalize_squad_str(text).split()


def token_f1(pred: str, gold: str) -> float:
    pred_toks = normalize_squad(pred)
    gold_toks = normalize_squad(gold)
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    p = num_same / len(pred_toks)
    r = num_same / len(gold_toks)
    return 2 * p * r / (p + r)


def parse_yes_no(raw: str) -> int | None:
    s = str(raw).strip().lower()
    if s.startswith("yes"):
        return 1
    if s.startswith("no"):
        return 0
    m = re.search(r"\b(yes|no)\b", s)
    if m:
        return 1 if m.group(1) == "yes" else 0
    return None


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers-input", default=str(root / "outputs" / "pilot_answers.parquet"))
    parser.add_argument("--prompt-file", default=str(root / "prompts" / "judge_prompt.txt"))
    parser.add_argument("--output", default=str(root / "outputs" / "pilot_judgments.parquet"))
    parser.add_argument("--cache-db", default=str(root / "outputs" / "llm_cache.sqlite"))
    parser.add_argument("--provider", required=True, choices=[*PROVIDERS.keys(), "string_f1"])
    parser.add_argument("--model", default="token_f1_0.5")
    parser.add_argument("--judge-name", default=None)
    parser.add_argument("--answerer-filter", nargs="*", default=None)
    parser.add_argument("--f1-threshold", type=float, default=0.5)
    parser.add_argument("--no-em-shortcircuit", action="store_true")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    ans_df = pd.read_parquet(args.answers_input)
    if args.answerer_filter:
        ans_df = ans_df[ans_df["answerer"].isin(args.answerer_filter)].reset_index(drop=True)

    judge_id = args.judge_name or f"{args.provider}:{args.model}"

    if args.provider == "string_f1":
        rows = []
        for _, row in ans_df.iterrows():
            cand = str(row["answer"] or "").strip()
            ref = str(row["reference"])
            f1 = token_f1(cand, ref)
            nc, nr = normalize_squad_str(cand), normalize_squad_str(ref)
            em = int(nc == nr and nr != "")
            cont = int(nr in nc and nr != "")
            rows.append(
                {
                    "input_type": row["input_type"],
                    "accent": row["accent"],
                    "qid": int(row["qid"]),
                    "asr_system": row["asr_system"],
                    "answerer": row["answerer"],
                    "judge": judge_id,
                    "raw_judgment": f"{f1:.4f}",
                    "correct": int(f1 >= args.f1_threshold),
                    "token_f1": float(f1),
                    "f1_correct": int(f1 >= args.f1_threshold),
                    "exact_match": em,
                    "ref_in_answer": cont,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "seconds": 0.0,
                    "cached": True,
                }
            )
    else:
        template = Path(args.prompt_file).read_text(encoding="utf-8").strip()
        cache = ResponseCache(args.cache_db)
        api_key = resolve_api_key(args.provider)
        rows = []
        for _, row in tqdm(ans_df.iterrows(), total=len(ans_df), desc=f"Judging ({judge_id})"):
            cand = str(row["answer"] or "").strip()
            ref = str(row["reference"])
            f1 = token_f1(cand, ref)
            nc, nr = normalize_squad_str(cand), normalize_squad_str(ref)
            em = int(nc == nr and nr != "")
            cont = int(nr in nc and nr != "")

            if not cand:
                res = {"response": "No", "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0, "cached": True}
            elif em == 1 and not args.no_em_shortcircuit:
                res = {"response": "EXACT_MATCH", "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0, "cached": True}
                parsed = 1
            else:
                prompt_text = (
                    template.replace("{prompt}", str(row["gold_prompt"]))
                    .replace("{reference}", ref)
                    .replace("{response}", cand)
                )
                res = cache.get(args.provider, args.model, prompt_text)
                if res is None:
                    res = call_chat(
                        provider=args.provider,
                        model=args.model,
                        user_prompt=prompt_text,
                        api_key=api_key,
                        temperature=0.0,
                        max_tokens=16,
                    )
                    cache.put(
                        args.provider,
                        args.model,
                        prompt_text,
                        res["response"],
                        res["prompt_tokens"],
                        res["completion_tokens"],
                        res["seconds"],
                    )
                parsed = parse_yes_no(res["response"])
            if not cand:
                parsed = 0
            rows.append(
                {
                    "input_type": row["input_type"],
                    "accent": row["accent"],
                    "qid": int(row["qid"]),
                    "asr_system": row["asr_system"],
                    "answerer": row["answerer"],
                    "judge": judge_id,
                    "raw_judgment": res["response"],
                    "correct": parsed,
                    "token_f1": float(f1),
                    "f1_correct": int(f1 >= args.f1_threshold),
                    "exact_match": em,
                    "ref_in_answer": cont,
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "seconds": res["seconds"],
                    "cached": res["cached"],
                }
            )

    out_df = pd.DataFrame(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.append and out_path.exists():
        prev = pd.read_parquet(out_path)
        prev = prev[~((prev["judge"] == judge_id) & (prev["answerer"].isin(out_df["answerer"].unique())))]
        out_df = pd.concat([prev, out_df], ignore_index=True)
    out_df.to_parquet(out_path, index=False)

    print(
        f"Saved {len(rows)} judgments for '{judge_id}' | "
        f"acc={out_df['correct'].mean():.3f} | unparsed={out_df['correct'].isna().sum()}"
    )


if __name__ == "__main__":
    main()
