# ---- Windows GPU fix: tell Python where the NVIDIA / PyTorch DLL files are ----
import os, site
for base in site.getsitepackages():
    for p in (
        os.path.join(base, "torch", "lib"),
        os.path.join(base, "nvidia", "cublas", "bin"),
        os.path.join(base, "nvidia", "cudnn", "bin"),
    ):
        if os.path.isdir(p):
            os.add_dll_directory(p)
            os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]

import io, sys, time, random
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, librosa
from datasets import load_from_disk, Audio
from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parent

model_name = sys.argv[1]                                  # "small" or "large-v3"
device = sys.argv[2] if len(sys.argv) > 2 else "cuda"     # "cuda" or "cpu"

ds = load_from_disk(str(ROOT / "sdqa_dataset"))
random.seed(42)
qids = sorted(random.sample(range(553), 9))
print("pilot question ids:", qids)


def load_audio(a):
    if a.get("bytes"):
        data, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
    else:
        data, sr = sf.read(a["path"], dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
    return data


def build_model(dev):
    compute = "int8_float16" if dev == "cuda" else "int8"
    m = WhisperModel(model_name, device=dev, compute_type=compute)
    segs, _ = m.transcribe(np.zeros(16000, dtype=np.float32), language="en")
    list(segs)
    return m


try:
    model = build_model(device)
except Exception as e:
    print("!! GPU/device failed:", e)
    print("!! Falling back to CPU")
    device = "cpu"
    model = build_model("cpu")
print("running on:", device)

rows = []
t_start = time.time()
for acc in ds.keys():
    d = ds[acc].cast_column("audio", Audio(decode=False))
    for q in qids:
        audio = load_audio(d[q]["audio"])
        t0 = time.time()
        segs, info = model.transcribe(
            audio,
            language="en",
            beam_size=1,                     # frozen greedy decoding (no beam search)
            temperature=0.0,
            condition_on_previous_text=False,
        )
        segs = list(segs)
        rows.append(dict(
            accent=acc, qid=q, system=model_name, device=device,
            truth=d[q]["prompt"],
            hyp=" ".join(s.text.strip() for s in segs),
            avg_logprob=float(np.mean([s.avg_logprob for s in segs])) if segs else None,
            no_speech_prob=float(max(s.no_speech_prob for s in segs)) if segs else None,
            seconds=round(time.time() - t0, 2)))
        print(acc, q, rows[-1]["hyp"])

out = ROOT / "outputs" / f"pilot_asr_{model_name}_{device}_greedy.csv"
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out, index=False)
print("saved:", out)
print("average seconds per clip:", round(np.mean([r["seconds"] for r in rows]), 2))
print("total minutes:", round((time.time() - t_start) / 60, 1))