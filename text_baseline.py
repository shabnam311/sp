import hashlib
import re
import sqlite3
import string
import sys
import time
from collections import Counter
from pathlib import Path

import ollama
import pandas as pd
from datasets import load_from_disk

ROOT = Path(__file__).resolve().parent
A_T = (ROOT / "prompts" / "answer_prompt.txt").read_text(encoding="utf-8")
J_T = (ROOT / "prompts" / "judge_prompt.txt").read_text(encoding="utf-8")

CACHE_DB = ROOT / "outputs" / "ollama_text_cache.sqlite"
CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
_CONN = sqlite3.connect(CACHE_DB)
_CONN.execute(
    """
    CREATE TABLE IF NOT EXISTS cache (
        model TEXT NOT NULL,
        max_tokens INTEGER NOT NULL,
        prompt_hash TEXT NOT NULL,
        response TEXT NOT NULL,
        PRIMARY KEY (model, max_tokens, prompt_hash)
    )
    """
)
_CONN.commit()

_NO_THINK_UNSUPPORTED: set[str] = set()
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def norm_text(s: str) -> str:
    s = str(s).lower()
    s = "".join(c for c in s if c not in string.punctuation)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    pt, gt = norm_text(pred).split(), norm_text(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = Counter(pt) & Counter(gt)
    n = sum(common.values())
    return (2 * n / (len(pt) + len(gt))) if n else 0.0


def ensure_model(model: str) -> None:
    """Verify an Ollama model exists locally; pull it automatically if missing."""
    listed = ollama.list()
    models = getattr(listed, "models", None) or listed.get("models", [])
    available = set()
    for m in models:
        name = getattr(m, "model", None) or (m.get("model") if isinstance(m, dict) else None) or getattr(m, "name", "")
        if name:
            available.add(name)
            if name.endswith(":latest"):
                available.add(name[: -len(":latest")])

    if model in available or f"{model}:latest" in available:
        return

    print(f"Model '{model}' not found locally. Pulling via Ollama...")
    last_pct = -1
    for prog in ollama.pull(model, stream=True):
        total = getattr(prog, "total", None) or (prog.get("total") if isinstance(prog, dict) else None)
        completed = getattr(prog, "completed", None) or (prog.get("completed") if isinstance(prog, dict) else None)
        if total and completed:
            pct = int(100 * completed / total)
            if pct >= last_pct + 10:
                print(f"  pulling {model}: {pct}%")
                last_pct = pct
    print(f"Pulled '{model}' successfully.")


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def chat(model: str, prompt: str, max_tokens: int, retries: int = 4) -> str:
    ph = _prompt_hash(prompt)
    row = _CONN.execute(
        "SELECT response FROM cache WHERE model=? AND max_tokens=? AND prompt_hash=?",
        (model, max_tokens, ph),
    ).fetchone()
    if row is not None:
        return row[0]

    opts = {"temperature": 0, "seed": 42, "num_predict": max_tokens}
    for attempt in range(retries):
        msgs = [{"role": "user", "content": prompt}]
        try:
            if model in _NO_THINK_UNSUPPORTED:
                r = ollama.chat(model=model, messages=msgs, options=opts)
            else:
                r = ollama.chat(model=model, messages=msgs, options=opts, think=False)
            text = (r["message"]["content"] or "").strip()
            _CONN.execute(
                "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?)",
                (model, max_tokens, ph, text),
            )
            _CONN.commit()
            return text
        except ollama.ResponseError as exc:
            err_msg = str(exc).lower()
            if "does not support thinking" in err_msg or exc.status_code == 400:
                _NO_THINK_UNSUPPORTED.add(model)
                continue
            if exc.status_code == 404:
                ensure_model(model)
                continue
            if attempt == retries - 1:
                raise
        except Exception as exc:
            if attempt == retries - 1:
                raise
            print(f"[retry {attempt + 1}/{retries}] {model}: {exc}")
        time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"Failed calling {model}")


def ans_prompt(q: str) -> str:
    p = A_T
    hit = False
    for ph in ("{prompt}", "{question}", "{q}"):
        if ph in p:
            p = p.replace(ph, q)
            hit = True
    return p if hit else p.rstrip() + "\nQuestion: " + q


def judge_prompt(q: str, ref, cand: str) -> str:
    return (
        J_T.replace("{prompt}", q)
        .replace("{reference}", str(ref))
        .replace("{response}", cand)
    )


def parse_yes_no(raw: str) -> int:
    s = raw.strip().strip("\"'. ").lower()
    if s.startswith("yes"):
        return 1
    if s.startswith("no"):
        return 0
    m = re.search(r"\b(yes|no)\b", s)
    return 1 if (m and m.group(1) == "yes") else 0


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python text_baseline.py <ANS_MODEL> <JUDGE_MODEL> [N=553]")
        sys.exit(1)

    ans_model, jdg_model = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 553

    ensure_model(ans_model)
    if jdg_model != ans_model:
        ensure_model(jdg_model)

    ds = load_from_disk(str(ROOT / "sdqa_dataset"))
    qs = ds["usa"]["prompt"][:n]
    refs = ds["usa"]["reference"][:n]

    t0 = time.time()

    answers: list[str] = []
    for i, q in enumerate(qs):
        answers.append(chat(ans_model, ans_prompt(q), 64))
        if (i + 1) % 50 == 0 or (i + 1) == len(qs):
            print(f"[answer] {i + 1}/{len(qs)} done ({(time.time() - t0) / 60:.1f} min)")

    rows = []
    for i, (q, ref, a) in enumerate(zip(qs, refs, answers)):
        j = chat(jdg_model, judge_prompt(q, ref, a), 5)
        f1 = token_f1(a, ref)
        na, nr = norm_text(a), norm_text(ref)
        rows.append(
            {
                "qid": i,
                "question": q,
                "reference": ref,
                "answer": a,
                "judge_raw": j,
                "correct": parse_yes_no(j),
                "token_f1": round(f1, 4),
                "f1_correct": int(f1 >= 0.5),
                "exact_match": int(na == nr and nr != ""),
                "ref_in_answer": int(nr in na and nr != ""),
            }
        )
        if (i + 1) % 50 == 0 or (i + 1) == len(qs):
            print(f"[judge]  {i + 1}/{len(qs)} done ({(time.time() - t0) / 60:.1f} min)")

    df = pd.DataFrame(rows)
    safe_ans = ans_model.replace(":", "_")
    safe_jdg = jdg_model.replace(":", "_")
    out_pair = ROOT / "outputs" / f"text_baseline_{safe_ans}__{safe_jdg}.csv"
    out_pair.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_pair, index=False)

    print(f"\nanswerer={ans_model} judge={jdg_model} questions={len(df)}")
    print(f"  LLM judge:    {df.correct.sum()}/{len(df)} ({df.correct.mean():.3f})")
    print(f"  Token F1>=.5: {df.f1_correct.sum()}/{len(df)} ({df.f1_correct.mean():.3f})")
    print(f"  Exact match:  {df.exact_match.sum()}/{len(df)} ({df.exact_match.mean():.3f})")
    print(f"  Ref in ans:   {df.ref_in_answer.sum()}/{len(df)} ({df.ref_in_answer.mean():.3f})")
    print("minutes:", round((time.time() - t0) / 60, 1))
    print(f"saved: {out_pair}")


if __name__ == "__main__":
    main()
