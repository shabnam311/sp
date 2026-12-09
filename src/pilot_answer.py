import os, time
import pandas as pd, ollama
from datasets import load_from_disk

MODEL = "qwen2.5:3b"

ANSWER_PROMPT = ("Answer the question with a short factual answer "
                 "(a few words or one sentence). Do not explain.\nQuestion: {q}")

# TEMPORARY pilot judge prompt (my own wording). On Day 4 you will replace it
# with the VoiceBench Appendix B prompt, copied from the paper by you.
JUDGE_PROMPT = ("You are grading a quiz answer.\n"
                "Question: {q}\nReference answer: {ref}\nCandidate answer: {cand}\n"
                "Does the candidate answer state the same fact as the reference answer? "
                "Reply with only Yes or No.")

def chat(prompt, max_tokens):
    r = ollama.chat(model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": 0, "seed": 42, "num_predict": max_tokens})
    return r["message"]["content"].strip()

ans_cache, judge_cache = {}, {}

def answer(text):
    if text not in ans_cache:
        ans_cache[text] = chat(ANSWER_PROMPT.format(q=text), 60)
    return ans_cache[text]

def judge(q, ref, cand):
    key = (q, ref, cand)
    if key not in judge_cache:
        out = chat(JUDGE_PROMPT.format(q=q, ref=ref, cand=cand), 5)
        judge_cache[key] = int(out.lower().startswith("yes"))
    return judge_cache[key]

t0 = time.time()
df = pd.read_csv("D:/sp/pilot_scores.csv")
ds = load_from_disk("D:/sp/sdqa_dataset")
refs = ds["usa"]["reference"]          # same row = same question in every accent

# T: answer from the correct text, once per question
T, text_answer = {}, {}
for q in sorted(df["qid"].unique()):
    truth = df.loc[df["qid"] == q, "truth"].iloc[0]
    text_answer[q] = answer(truth)
    T[q] = judge(truth, refs[q], text_answer[q])

rows = []
for r in df.itertuples():
    hyp = "" if pd.isna(r.hyp) else str(r.hyp)
    a = answer(hyp)
    rows.append(dict(accent=r.accent, qid=r.qid, system=r.system,
                     question=r.truth, reference=refs[r.qid], hyp=hyp,
                     text_answer=text_answer[r.qid], speech_answer=a,
                     T_correct=T[r.qid],
                     S_correct=judge(r.truth, refs[r.qid], a)))
out = pd.DataFrame(rows)
out["loss"] = ((out["T_correct"] == 1) & (out["S_correct"] == 0)).astype(int)
out["recovery"] = ((out["T_correct"] == 0) & (out["S_correct"] == 1)).astype(int)
out.to_csv("D:/sp/outputs/pilot_answers.csv", index=False)

print("\nOverall by system (share of rows):")
print(out.groupby("system")[["T_correct", "S_correct", "loss", "recovery"]].mean().round(3))
print("\nCounts by system and accent:")
print(out.groupby(["system", "accent"])[["S_correct", "loss", "recovery"]].sum())
print("\nsaved D:/sp/outputs/pilot_answers.csv")
print("minutes:", round((time.time() - t0) / 60, 2))