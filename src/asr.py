"""Day 2 & Phase 2 ASR runner using faster-whisper.

Supports:
  --mode pilot : 9 fixed-seed qids x 11 accents = 99 clips -> outputs/pilot_asr.parquet
  --mode full  : all 553 qids x 11 accents = 6,083 clips (resumable batches)
"""

import argparse
import io
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf


def _register_cuda_dlls() -> None:
    """Ensure PyTorch / NVIDIA pip CUDA & cuDNN DLL directories are discoverable on Windows."""
    if sys.platform != "win32":
        return
    site_pkgs = Path(sys.prefix) / "Lib" / "site-packages"
    candidate_dirs = [site_pkgs / "torch" / "lib"]
    nvidia_root = site_pkgs / "nvidia"
    if nvidia_root.exists():
        candidate_dirs.extend(p / "bin" for p in nvidia_root.iterdir() if (p / "bin").is_dir())
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    for d in candidate_dirs:
        if d.is_dir():
            s = str(d)
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(s)
            if s not in path_entries:
                path_entries.insert(0, s)
    os.environ["PATH"] = os.pathsep.join(path_entries)


_register_cuda_dlls()

from datasets import Audio, load_from_disk  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402


def decode_audio_16k(audio_item: dict) -> tuple[np.ndarray, float]:
    """Decode audio bytes (or array) into mono float32 at 16 kHz and return (array, duration_sec)."""
    if "array" in audio_item and audio_item["array"] is not None:
        arr = np.asarray(audio_item["array"], dtype=np.float32)
        sr = int(audio_item["sampling_rate"])
    else:
        raw = audio_item.get("bytes")
        if raw is not None:
            arr, sr = sf.read(io.BytesIO(raw), dtype="float32")
        else:
            arr, sr = sf.read(audio_item["path"], dtype="float32")
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    if sr != 16000:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
        sr = 16000
    arr = np.asarray(arr, dtype=np.float32)
    duration = len(arr) / float(sr)
    return arr, duration


def query_gpu_mem_mb() -> int | None:
    """Return current GPU memory used in MiB via nvidia-smi, or None if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def get_pilot_qids(n_total: int = 553, k: int = 9, seed: int = 42) -> list[int]:
    rng = random.Random(seed)
    return sorted(rng.sample(range(n_total), k))


def run_model_on_qids(
    ds,
    model_name: str,
    compute_type: str,
    qids_by_accent: dict[str, list[int]],
    beam_size: int = 1,
    out_partial_path: Path | None = None,
    save_every: int = 100,
) -> tuple[pd.DataFrame, dict]:
    print(f"\n=== Loading Whisper '{model_name}' (compute_type={compute_type}) ===")
    t_load = time.time()
    model = WhisperModel(model_name, device="cuda", compute_type=compute_type)
    load_secs = time.time() - t_load
    mem_after_load = query_gpu_mem_mb()
    print(f"Loaded '{model_name}' in {load_secs:.2f}s | GPU mem used: {mem_after_load} MiB")

    existing_keys: set[tuple[str, int]] = set()
    rows: list[dict] = []
    if out_partial_path and out_partial_path.exists():
        prev = pd.read_parquet(out_partial_path)
        rows = prev.to_dict("records")
        existing_keys = {(r["accent"], int(r["qid"])) for r in rows}
        print(f"Resuming from {out_partial_path}: {len(existing_keys)} clips already done.")

    peak_mem = mem_after_load or 0
    total_infer_secs = 0.0
    n_new = 0

    for acc in ds.keys():
        d = ds[acc].cast_column("audio", Audio(decode=False))
        for q in qids_by_accent[acc]:
            if (acc, q) in existing_keys:
                continue
            arr, dur = decode_audio_16k(d[q]["audio"])
            t0 = time.time()
            segs, _info = model.transcribe(
                arr,
                language="en",
                beam_size=beam_size,
                temperature=0.0,
                condition_on_previous_text=False,
            )
            segs = list(segs)
            dt = time.time() - t0
            total_infer_secs += dt
            text = " ".join(s.text.strip() for s in segs).strip()
            rows.append(
                {
                    "accent": acc,
                    "qid": int(q),
                    "system": model_name,
                    "compute_type": compute_type,
                    "hyp": text,
                    "avg_logprob": float(np.mean([s.avg_logprob for s in segs])) if segs else None,
                    "no_speech_prob": float(np.max([s.no_speech_prob for s in segs])) if segs else None,
                    "duration_sec": float(dur),
                    "seconds": float(dt),
                }
            )
            n_new += 1
            if n_new % 20 == 0 or n_new == 1:
                m = query_gpu_mem_mb()
                if m is not None and m > peak_mem:
                    peak_mem = m
            if out_partial_path and n_new % save_every == 0:
                pd.DataFrame(rows).to_parquet(out_partial_path, index=False)
                print(f"  checkpoint saved ({len(rows)} rows)")

    df = pd.DataFrame(rows)
    if out_partial_path:
        df.to_parquet(out_partial_path, index=False)

    m_end = query_gpu_mem_mb()
    if m_end is not None and m_end > peak_mem:
        peak_mem = m_end

    stats = {
        "model": model_name,
        "compute_type": compute_type,
        "load_sec": round(load_secs, 2),
        "new_clips": n_new,
        "total_infer_sec": round(total_infer_secs, 2),
        "sec_per_clip": round(total_infer_secs / max(n_new, 1), 3),
        "peak_gpu_mem_mib": peak_mem,
    }
    print(f"Finished '{model_name}': {stats}")

    del model
    import gc
    gc.collect()
    return df, stats


def main() -> None:
    ROOT = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=str(ROOT / "sdqa_dataset"))
    parser.add_argument("--out-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--models", nargs="+", default=["small", "large-v3"])
    parser.add_argument("--compute-type", default="int8_float16")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_from_disk(args.dataset_dir)
    accents = list(ds.keys())

    if args.mode == "pilot":
        qids = get_pilot_qids(len(ds[accents[0]]), k=9, seed=args.seed)
        print(f"Pilot qids (seed={args.seed}): {qids}")
        qids_by_accent = {acc: qids for acc in accents}
        out_path = out_dir / "pilot_asr.parquet"
    else:
        qids_by_accent = {acc: list(range(len(ds[acc]))) for acc in accents}
        out_path = out_dir / "full_asr.parquet"

    dfs = []
    all_stats = []
    for model_name in args.models:
        partial = out_dir / f"{args.mode}_asr_{model_name.replace('/', '_')}.parquet"
        df_m, st = run_model_on_qids(
            ds,
            model_name=model_name,
            compute_type=args.compute_type,
            qids_by_accent=qids_by_accent,
            beam_size=args.beam_size,
            out_partial_path=partial,
        )
        dfs.append(df_m)
        all_stats.append(st)

    combined = pd.concat(dfs, ignore_index=True)
    combined.to_parquet(out_path, index=False)
    print(f"\nSaved {len(combined)} total rows to {out_path}")
    print(pd.DataFrame(all_stats).to_string(index=False))


if __name__ == "__main__":
    main()
