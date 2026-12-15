import sys, time
from pathlib import Path
import pandas as pd
from datasets import load_from_disk

from text_baseline import chat, ans_prompt, judge_prompt, ensure_model, norm_text, token_f1, parse_yes_no

ROOT = Path(__file__).resolve().parent
ANS = sys.argv[1] if len(sys.argv) > 1 else "qwen3:8b"
JDG = sys.argv[2] if len(sys.argv) > 2 else "mistral:7b"
SCORES_CSV = sys.argv[3] if len(sys.argv) > 3 else str(ROOT / "outputs" / "pilot_scores_greedy.csv")

ensure_model(ANS)
if JDG != ANS:
    ensure_model(JDG)

t0 = time.time()
df = pd.read_csv(SCORES_CSV)
ds = load_from_disk(str(ROOT / "sdqa_dataset"))
refs = ds["usa"]["reference"]

# Pass 1: answer all unique clean-text prompts and ASR hypotheses (no VRAM model swapping)
unique_texts = {}
for q in sorted(df["qid"].unique()):
    truth = df.loc[df["qid"] == q, "truth"].iloc[0]
    unique_texts[truth] = None
for h in df["hyp"]:
    s = "" if pd.isna(h) else str(h)
    unique_texts[s] = None

for idx, txt in enumerate(unique_texts):
    unique_texts[txt] = "" if not txt.strip() else chat(ANS, ans_prompt(txt), 64)
print(f"[answer] {len(unique_texts)} unique prompts done ({(time.time() - t0) / 60:.1f} min)")

# Pass 2: judge all unique (question, reference, candidate) triples
judge_cache = {}
for q in sorted(df["qid"].unique()):
    truth = df.loc[df["qid"] == q, "truth"].iloc[0]
    ta = unique_texts[truth]
    key = (truth, str(refs[q]), ta)
    if key not in judge_cache:
        judge_cache[key] = parse_yes_no(chat(JDG, judge_prompt(*key), 5)) if ta else 0

rows = []
for r in df.itertuples():
    hyp = "" if pd.isna(r.hyp) else str(r.hyp)
    ta = unique_texts[r.truth]
    sa = unique_texts[hyp]
    t_key = (r.truth, str(refs[r.qid]), ta)
    s_key = (r.truth, str(refs[r.qid]), sa)
    if s_key not in judge_cache:
        judge_cache[s_key] = parse_yes_no(chat(JDG, judge_prompt(*s_key), 5)) if sa else 0

    ref_s = str(refs[r.qid])
    n_ta, n_sa, n_ref = norm_text(ta), norm_text(sa), norm_text(ref_s)
    rows.append(dict(
        accent=r.accent, qid=r.qid, system=r.system,
        question=r.truth, reference=ref_s, hyp=hyp,
        wer=r.wer, semdist=r.semdist,
        text_answer=ta, speech_answer=sa,
        T_correct=judge_cache[t_key], S_correct=judge_cache[s_key],
        T_f1=int(token_f1(ta, ref_s) >= 0.5), S_f1=int(token_f1(sa, ref_s) >= 0.5),
        T_em=int(n_ta == n_ref and n_ref != ""), S_em=int(n_sa == n_ref and n_ref != ""),
        T_cont=int(n_ref in n_ta and n_ref != ""), S_cont=int(n_ref in n_sa and n_ref != ""),
        consistent=int(n_ta == n_sa),
    ))

out = pd.DataFrame(rows)
out["loss_judge"] = ((out["T_correct"] == 1) & (out["S_correct"] == 0)).astype(int)
out["loss_f1"] = ((out["T_f1"] == 1) & (out["S_f1"] == 0)).astype(int)
out["recovery_judge"] = ((out["T_correct"] == 0) & (out["S_correct"] == 1)).astype(int)

safe_ans, safe_jdg = ANS.replace(":", "_"), JDG.replace(":", "_")
out_path = ROOT / "outputs" / f"pilot_answers_{safe_ans}__{safe_jdg}.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(out_path, index=False)

print("\nOverall by system (share of rows):")
print(out.groupby("system")[["T_correct", "S_correct", "loss_judge", "T_f1", "S_f1", "loss_f1", "consistent"]].mean().round(3))
print("\nGate G2 (count of clean-text-correct & ASR-flipped items):")
print(out.groupby("system")[["loss_judge", "loss_f1"]].sum())
print(f"\nsaved {out_path} ({round((time.time() - t0) / 60, 2)} min)")