"""Day 3 & Phase 3 Answerer runner (API + local Ollama), with SQLite caching.

Runs closed-book short factual answering at temperature=0 on:
  1) true question text (`prompt`, once per unique qid)
  2) ASR transcripts (`hyp` for each system in pilot_asr / full_asr)
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import string
import time
from pathlib import Path

import pandas as pd
import requests
from datasets import load_from_disk
from tqdm import tqdm


def _ollama_chat_url() -> str:
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip().rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    return f"{host}/api/chat"


PROVIDERS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "deepseek": "https://api.deepseek.com/v1/chat/completions",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    "ollama": _ollama_chat_url(),
    "anthropic": "https://api.anthropic.com/v1/messages",
}


class ResponseCache:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cache (
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_hash TEXT NOT NULL,
                prompt_text TEXT NOT NULL,
                response TEXT NOT NULL,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                seconds REAL,
                created_at REAL,
                PRIMARY KEY (provider, model, prompt_hash)
            )
            """
        )
        self.conn.commit()

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, provider: str, model: str, prompt_text: str) -> dict | None:
        h = self._hash(prompt_text)
        cur = self.conn.execute(
            "SELECT response, prompt_tokens, completion_tokens, seconds FROM cache "
            "WHERE provider=? AND model=? AND prompt_hash=?",
            (provider, model, h),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return {
            "response": row[0],
            "prompt_tokens": row[1],
            "completion_tokens": row[2],
            "seconds": row[3],
            "cached": True,
        }

    def put(
        self,
        provider: str,
        model: str,
        prompt_text: str,
        response: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        seconds: float,
    ) -> None:
        h = self._hash(prompt_text)
        self.conn.execute(
            "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (provider, model, h, prompt_text, response, prompt_tokens, completion_tokens, seconds, time.time()),
        )
        self.conn.commit()


_NO_THINK_UNSUPPORTED: set[str] = set()


def call_chat(
    provider: str,
    model: str,
    user_prompt: str,
    api_key: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 64,
    system_prompt: str | None = None,
    max_retries: int = 5,
    seed: int = 42,
) -> dict:
    """Call an LLM chat endpoint with retries and return response + token counts + latency."""
    url = _ollama_chat_url() if provider == "ollama" else PROVIDERS[provider]
    for attempt in range(max_retries):
        t0 = time.time()
        try:
            if provider == "ollama":
                msgs = []
                if system_prompt:
                    msgs.append({"role": "system", "content": system_prompt})
                msgs.append({"role": "user", "content": user_prompt})
                payload = {
                    "model": model,
                    "messages": msgs,
                    "stream": False,
                    "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens},
                }
                if model not in _NO_THINK_UNSUPPORTED:
                    payload["think"] = False
                r = requests.post(url, json=payload, timeout=120)
                if r.status_code == 400 and "think" in payload and "does not support thinking" in r.text.lower():
                    _NO_THINK_UNSUPPORTED.add(model)
                    payload.pop("think", None)
                    r = requests.post(url, json=payload, timeout=120)
                r.raise_for_status()
                data = r.json()
                dt = time.time() - t0
                text = (data.get("message", {}).get("content") or "").strip()
                return {
                    "response": text,
                    "prompt_tokens": data.get("prompt_eval_count"),
                    "completion_tokens": data.get("eval_count"),
                    "seconds": dt,
                    "cached": False,
                }

            if provider == "anthropic":
                if not api_key:
                    raise RuntimeError("Missing API key for anthropic (set ANTHROPIC_API_KEY).")
                headers = {
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                }
                payload = {
                    "model": model,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "messages": [{"role": "user", "content": user_prompt}],
                }
                if system_prompt:
                    payload["system"] = system_prompt
                r = requests.post(url, headers=headers, json=payload, timeout=60)
                r.raise_for_status()
                data = r.json()
                dt = time.time() - t0
                text = "".join(b.get("text", "") for b in data.get("content", [])).strip()
                usage = data.get("usage", {})
                return {
                    "response": text,
                    "prompt_tokens": usage.get("input_tokens"),
                    "completion_tokens": usage.get("output_tokens"),
                    "seconds": dt,
                    "cached": False,
                }

            # OpenAI-compatible providers
            if not api_key:
                raise RuntimeError(f"Missing API key for provider '{provider}'.")
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            msgs = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": user_prompt})
            payload = {
                "model": model,
                "messages": msgs,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            r = requests.post(url, headers=headers, json=payload, timeout=60)
            r.raise_for_status()
            data = r.json()
            dt = time.time() - t0
            text = (data["choices"][0]["message"]["content"] or "").strip()
            usage = data.get("usage", {})
            return {
                "response": text,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "seconds": dt,
                "cached": False,
            }
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            wait = min(2 ** attempt, 30)
            print(f"[retry {attempt + 1}/{max_retries}] {provider}/{model} error: {exc}; sleeping {wait}s")
            time.sleep(wait)
    raise RuntimeError("Unreachable")


def resolve_api_key(provider: str, explicit_key: str | None = None) -> str | None:
    if explicit_key:
        return explicit_key
    env_map = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "groq": "GROQ_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "ollama": None,
    }
    var = env_map.get(provider)
    if var is None:
        return None
    val = os.environ.get(var)
    if not val and provider == "gemini":
        val = os.environ.get("GOOGLE_API_KEY")
    return val


def strip_surface_form(text: str) -> str:
    s = "".join(ch for ch in str(text).lower() if ch not in string.punctuation)
    return re.sub(r"\s+", " ", s).strip()


def build_answer_jobs(
    asr_df: pd.DataFrame,
    ds_prompts: dict[int, str],
    ds_refs: dict[int, str],
    include_surface_control: bool = True,
) -> list[dict]:
    jobs = []
    unique_qids = sorted(asr_df["qid"].unique().tolist())
    for q in unique_qids:
        q = int(q)
        jobs.append(
            {
                "input_type": "text",
                "accent": "text",
                "qid": q,
                "asr_system": "gold_text",
                "question_text": ds_prompts[q],
                "gold_prompt": ds_prompts[q],
                "reference": ds_refs[q],
            }
        )
    if include_surface_control:
        for q in unique_qids:
            q = int(q)
            jobs.append(
                {
                    "input_type": "text_surface",
                    "accent": "text_surface",
                    "qid": q,
                    "asr_system": "gold_text_lower_nopunct",
                    "question_text": strip_surface_form(ds_prompts[q]),
                    "gold_prompt": ds_prompts[q],
                    "reference": ds_refs[q],
                }
            )
    for _, row in asr_df.iterrows():
        q = int(row["qid"])
        jobs.append(
            {
                "input_type": "asr",
                "accent": row["accent"],
                "qid": q,
                "asr_system": row["system"],
                "question_text": str(row["hyp"] or "").strip(),
                "gold_prompt": ds_prompts[q],
                "reference": ds_refs[q],
            }
        )
    return jobs


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--asr-input", default=str(root / "outputs" / "full_asr.parquet"))
    parser.add_argument("--dataset-dir", default=str(root / "sdqa_dataset"))
    parser.add_argument("--prompt-file", default=str(root / "prompts" / "answer_prompt.txt"))
    parser.add_argument("--output", default=str(root / "outputs" / "full_answers.parquet"))
    parser.add_argument("--cache-db", default=str(root / "outputs" / "llm_cache.sqlite"))
    parser.add_argument("--provider", required=True, choices=list(PROVIDERS.keys()))
    parser.add_argument("--model", required=True)
    parser.add_argument("--answerer-name", default=None)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-surface-control", action="store_true")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    template = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    asr_df = pd.read_parquet(args.asr_input)
    ds = load_from_disk(args.dataset_dir)
    usa = ds["usa"]
    ds_prompts = {i: p for i, p in enumerate(usa["prompt"])}
    ds_refs = {i: r for i, r in enumerate(usa["reference"])}

    jobs = build_answer_jobs(
        asr_df,
        ds_prompts,
        ds_refs,
        include_surface_control=not args.skip_surface_control,
    )
    cache = ResponseCache(args.cache_db)
    api_key = resolve_api_key(args.provider)
    answerer_id = args.answerer_name or f"{args.provider}:{args.model}"

    rows = []
    for job in tqdm(jobs, desc=f"Answering ({answerer_id})"):
        q_text = job["question_text"]
        if not q_text:
            res = {"response": "", "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0, "cached": True}
        else:
            prompt_text = template.format(question=q_text)
            res = cache.get(args.provider, args.model, prompt_text)
            if res is None:
                res = call_chat(
                    provider=args.provider,
                    model=args.model,
                    user_prompt=prompt_text,
                    api_key=api_key,
                    temperature=0.0,
                    max_tokens=args.max_tokens,
                    seed=args.seed,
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
        rows.append(
            {
                **job,
                "answerer": answerer_id,
                "provider": args.provider,
                "model": args.model,
                "answer": res["response"],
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
        prev = prev[prev["answerer"] != answerer_id]
        out_df = pd.concat([prev, out_df], ignore_index=True)
    out_df.to_parquet(out_path, index=False)

    print(
        f"Saved {len(rows)} rows for '{answerer_id}' to {out_path} | "
        f"prompt_tokens={out_df['prompt_tokens'].sum()}, "
        f"completion_tokens={out_df['completion_tokens'].sum()}, "
        f"mean_sec={out_df['seconds'].mean():.3f}"
    )


if __name__ == "__main__":
    main()
