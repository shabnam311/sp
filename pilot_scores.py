import pandas as pd, numpy as np, jiwer, spacy
from whisper_normalizer.english import EnglishTextNormalizer
from sentence_transformers import SentenceTransformer, util

norm = EnglishTextNormalizer()
nlp = spacy.load("en_core_web_sm")
emb = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

CONTENT = {"NOUN", "PROPN", "VERB", "ADJ", "NUM"}   # key-word rule: freeze this
DROP = {"be", "have", "do"}

def content_lemmas(text):
    return [t.lemma_.lower() for t in nlp(text)
            if t.pos_ in CONTENT and not t.is_stop and t.lemma_.lower() not in DROP]

def score_row(truth, hyp):
    r = norm(truth)
    h = norm(str(hyp) if pd.notna(hyp) else "")
    wer = jiwer.wer(r, h)
    cer = jiwer.cer(r, h)
    rl = content_lemmas(r)
    hl = set(content_lemmas(h))
    kwe = (sum(l not in hl for l in rl) / len(rl)) if rl else 0.0
    e = emb.encode([r, h], convert_to_tensor=True)
    sem = 1 - float(util.cos_sim(e[0], e[1]))
    return wer, cer, kwe, sem

import glob
def find(name):
    hits = glob.glob(f"D:/sp/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"Could not find {name} anywhere under D:/sp")
    print("using:", hits[0])
    return hits[0]

df = pd.concat([
    pd.read_csv(find("pilot_asr_small_cuda.csv")),
    pd.read_csv(find("pilot_asr_large-v3_cuda.csv")),
], ignore_index=True)

scores = [score_row(t, h) for t, h in zip(df["truth"], df["hyp"])]
df[["wer", "cer", "kwe", "semdist"]] = pd.DataFrame(scores, index=df.index)

df.to_csv("D:/sp/pilot_scores.csv", index=False)

print("\nMean error scores by system and accent (higher = worse):")
summary = df.groupby(["system", "accent"])[["wer", "cer", "kwe", "semdist"]].mean().round(3)
print(summary.to_string())

print("\nOverall by system:")
print(df.groupby("system")[["wer", "cer", "kwe", "semdist"]].mean().round(3))
print("\nsaved D:/sp/pilot_scores.csv")