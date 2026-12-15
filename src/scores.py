"""Day 3 & Phase 2 error scores: WER, CER, Key-Word Error (KWE), Meaning Distance (SemDist).

Computes all four scores against the normalized reference question text (`prompt`)
from the SD-QA dataset, using Whisper EnglishTextNormalizer, jiwer, spaCy en_core_web_sm,
and SentenceTransformer all-MiniLM-L6-v2 on CPU.
"""

import argparse
from pathlib import Path

import jiwer
import pandas as pd
import spacy
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm
from whisper_normalizer.english import EnglishTextNormalizer

CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "NUM"}
DROP_LEMMAS = {"be", "have", "do"}


def content_lemmas(nlp, text: str) -> list[str]:
    return [
        tok.lemma_.lower()
        for tok in nlp(text)
        if tok.pos_ in CONTENT_POS
        and not tok.is_stop
        and tok.lemma_.lower() not in DROP_LEMMAS
    ]


def compute_scores(df: pd.DataFrame, ds_prompts: dict[int, str], ds_refs: dict[int, str]) -> pd.DataFrame:
    norm = EnglishTextNormalizer()
    nlp = spacy.load("en_core_web_sm")
    emb = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

    # Precompute normalized reference prompts, lemmas, and embeddings per unique qid
    unique_qids = sorted(df["qid"].unique().tolist())
    ref_cache = {}
    for q in unique_qids:
        r_raw = ds_prompts[int(q)]
        r_norm = norm(r_raw)
        rl = content_lemmas(nlp, r_norm)
        ref_cache[int(q)] = (r_raw, r_norm, rl)

    ref_norms = [ref_cache[q][1] for q in unique_qids]
    ref_embs = emb.encode(ref_norms, convert_to_tensor=True, show_progress_bar=False)
    ref_emb_map = {q: ref_embs[i] for i, q in enumerate(unique_qids)}

    hyps_raw = df["hyp"].fillna("").astype(str).tolist()
    hyps_norm = [norm(h) for h in hyps_raw]
    hyp_embs = emb.encode(hyps_norm, convert_to_tensor=True, batch_size=64, show_progress_bar=False)

    rows = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Scoring"):
        q = int(row["qid"])
        r_raw, r_norm, rl = ref_cache[q]
        h_norm = hyps_norm[idx]

        if not r_norm:
            wer = None
            cer = None
        elif not h_norm:
            wer = 1.0
            cer = 1.0
        else:
            wer = float(jiwer.wer(r_norm, h_norm))
            cer = float(jiwer.cer(r_norm, h_norm))

        hl = set(content_lemmas(nlp, h_norm)) if h_norm else set()
        kwe = (sum(l not in hl for l in rl) / len(rl)) if rl else 0.0

        sem = 1.0 - float(util.cos_sim(ref_emb_map[q], hyp_embs[idx]))

        rows.append(
            {
                **row.to_dict(),
                "prompt": r_raw,
                "reference": ds_refs[q],
                "prompt_norm": r_norm,
                "hyp_norm": h_norm,
                "wer": wer,
                "cer": cer,
                "kwe": float(kwe),
                "semdist": float(sem),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(root / "outputs" / "pilot_asr.parquet"))
    parser.add_argument("--output", default=str(root / "outputs" / "pilot_scores.parquet"))
    parser.add_argument("--dataset-dir", default=str(root / "sdqa_dataset"))
    args = parser.parse_args()

    df = pd.read_parquet(args.input).reset_index(drop=True)
    ds = load_from_disk(args.dataset_dir)
    usa = ds["usa"]
    ds_prompts = {i: p for i, p in enumerate(usa["prompt"])}
    ds_refs = {i: r for i, r in enumerate(usa["reference"])}

    scored = compute_scores(df, ds_prompts, ds_refs)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(args.output, index=False)
    print(f"Saved {len(scored)} rows to {args.output}")
    print(
        scored.groupby(["system", "accent"])[["wer", "cer", "kwe", "semdist"]]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
