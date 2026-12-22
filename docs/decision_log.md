# Decision Log

Use this template for every design, model, gate, or scope decision:

```text
Date:
Decision:
Alternatives considered:
Reason (with evidence or measurement):
Affects (RQ / phase):
Frozen plan changed? (yes/no; if yes, tag a new version and say why)
```

---

Date: 2026-12-05
Decision: Use dataset row index (`0..552`) as `qid` across all 11 VoiceBench `sd-qa` splits, and decode audio via `Audio(decode=False)` + `soundfile` + `librosa`.
Alternatives considered: Align by prompt text; install `torchcodec` + `ffmpeg`.
Reason (with evidence or measurement): Verified 0 prompt mismatches and 0 reference mismatches across all 11 splits (553 rows each). `datasets>=5` raises `torchcodec` `ImportError` on default decoding; `decode=False` avoids it cleanly.
Affects (RQ / phase): All phases.
Frozen plan changed? (yes/no; if yes, tag a new version and say why): No (pre-freeze Phase 1).

---

Date: 2026-12-05
Decision: Keep speaker-cluster sensitivity analysis in the appendix and state accent–speaker confounding in Limitations.
Alternatives considered: Include speaker random intercepts in the primary paper model; drop speaker metadata completely.
Reason (with evidence or measurement): VoiceBench `sd-qa` contains no speaker IDs, but `ffaisal93/SD-QA` `asr_output_with_metadata_eng.csv` (`test` + `dev`) maps 551/553 questions to `user_id` (8–28 unique speakers per accent; 4–7 in `test`). See `data_check.md`.
Affects (RQ / phase): RQ1, RQ2, Limitations (Phase 4–5).
Frozen plan changed? (yes/no; if yes, tag a new version and say why): No (pre-freeze Phase 1).

---

Date: 2026-12-14
Decision: Keep `qwen3:8b` (`think=False`) as Primary answerer and delete `qwen2.5:3b` (not needed; skip conditional `Qwen3-4B-Instruct-2507` unless `gemma3:4b` also needs fallback).
Alternatives considered: Add `Qwen/Qwen3-4B-Instruct-2507` unconditionally.
Reason (with evidence or measurement): On all 553 clean-text questions (`outputs/text_baseline_qwen3_8b__llama3.2_3b.csv`), `qwen3:8b` scored `242/553` (0.438) under `token_f1 >= 0.5` and `154/553` (0.278) under `ref_in_answer`, clearing Gate G1 (~150).
Affects (RQ / phase): Phase 1 Gate G1, Phase 2–4.
Frozen plan changed? (yes/no; if yes, tag a new version and say why): No (pre-freeze Phase 1).

---

Date: 2026-12-14
Decision: Reject `llama3.2:3b` as the main LLM judge; select and validate a replacement judge via Gate G3 before freezing.
Alternatives considered: Keep `llama3.2:3b` as local judge.
Reason (with evidence or measurement): On `outputs/text_baseline_qwen3_8b__llama3.2_3b.csv`, `llama3.2:3b` marked 29/120 (24.2%) normalized exact-match answers as `"No"` (e.g., `"London Breed"`, `"Chechen."`, `"1997."`, `"Tsai Ing-wen"`).
Affects (RQ / phase): RQ3, Phase 1 Gate G3, Phase 2–3.
Frozen plan changed? (yes/no; if yes, tag a new version and say why): No (pre-freeze Phase 1).

---

Date: 2026-12-14
Decision: Switch ASR decoding in `pilot_asr.py` and `src/asr.py` from `beam_size=5` to greedy decoding (`beam_size=1`, `temperature=0.0`).
Alternatives considered: Keep `beam_size=5`.
Reason (with evidence or measurement): Aligns code with Section 1.1 of the updated 14 Dec 2026 plan before running Phase 1 Gate G2 and Phase 2.
Affects (RQ / phase): Phase 1–2 ASR runs.
Frozen plan changed? (yes/no; if yes, tag a new version and say why): No (pre-freeze Phase 1).

---

Date: 2026-12-15
Decision: Record quantized Ollama GGUF specs (`ollama 0.40.22`: `qwen3:8b` ID `500a1f067a9f` `Q4_K_M`, `gemma3:4b` ID `68ceab7e468a` `Q4_K_M`), add `KWE` + `SemDist` alongside `WER` as RQ2 predictors, short-circuit normalized exact matches before calling the judge, and test candidate different-family judges on a 100-item stratified G3 set (`kappa >= 0.7`, `<10%` false rejection on exact matches).
Alternatives considered: Keep only `WER` for RQ2; run G3 on 30–50 items; send exact matches to the LLM judge.
Reason (with evidence or measurement): Pilot `KWE` (`0.094`/`0.169`) exceeds `WER` (`0.059`/`0.114`) because errors hit content entities. 100 stratified items give ~±6% uncertainty vs wider CIs at 30–50 items. `llama3.2:3b` rejected 29/120 (`24.2%`) exact matches on `qwen3:8b` and 16/110 (`14.5%`) on `gemma3:4b`.
Affects (RQ / phase): Phase 1 Gate G3, Phase 2–4 judging & RQ2.
Frozen plan changed? (yes/no; if yes, tag a new version and say why): No (pre-freeze Phase 1).

---

Date: 2026-12-15
Decision: Simplify Phase 1/2: drop formal G1/G2 gates and speaker-cluster analysis; keep Gate G3 as the sole pre-run gate; add partial-answer and truncated-reference rules to `docs/rubric.md` and `prompts/judge_prompt.txt`.
Alternatives considered: Keep formal G1/G2 thresholds and speaker-cluster model.
Reason (with evidence or measurement): Both answering LLMs are chosen (`qwen3:8b`, `gemma3:4b`) and full-run ASR + LLM timing is ~1.5 hours total, so full-run flip counts directly answer RQ2 power. Updating the rubric addresses the mismatch between human partial-date labels (`9/9` marked 1 in `g3_pilot_100_gold.csv`) and the raw VoiceBench prompt.
Affects (RQ / phase): Phase 1–5.
Frozen plan changed? (yes/no; if yes, tag a new version and say why): No (pre-freeze Phase 1).

---

Date: 2026-12-15
Decision: Lock `mistral:7b` (`6577803aa9a0`, `Q4_K_M`) as primary judge, stop judge benchmarking (cancel `llama3.1:8b` pull, skip Gemini cross-check), separate the G3 100-item selection set from a fresh ~200-item uniform random PPI/RQ3 sample, and freeze `docs/analysis_plan.md` before the full run.
Alternatives considered: Pull and benchmark `llama3.1:8b` and Gemini API; reuse the 100 G3 items for PPI.
Reason (with evidence or measurement): On `outputs/g3_pilot_100_gold.csv` (n=100), `mistral:7b` achieved `0.970` agreement (Wilson 95% CI `[0.915, 0.990]`), `kappa = 0.911` (`0.914` pre-rubric-edit, `outputs/g3/g3_eval_rubric_v2_local.csv` & `outputs/g3/g3_eval_mistral7b.csv`), and `0/30` exact-match false rejections—beating `phi4-mini` (`kappa = 0.794`, `outputs/g3/g3_eval_phi4mini.csv`) and `llama3.2:3b` (`kappa = 0.668` post-rubric, `0.544` pre-rubric). Reusing G3 items for PPI would violate i.i.d. / non-double-dipping assumptions.
Affects (RQ / phase): Phase 1 freeze, Phase 2–4 judging & RQ3/PPI.
Frozen plan changed? (yes/no; if yes, tag a new version and say why): Frozen prior to Phase 2.

## 2026-12-15: Final answerers
Decision: qwen3:14b (bdbd181c33f2) and gemma3:12b (b92b218582c5), think=False, Q4_K_M; judge mistral:7b (6577803aa9a0). Runtime: Ollama on A100.
Evidence (judge-correct /553): gemma3:12b 410, qwen3:14b 409, qwen3:8b 368, gemma3:4b 339.
Reason: 14B beats 8B by ~11% and 12B beats 4B by ~21%, so more clean-correct items can flip under ASR. Different families. Chosen before any accent results. 70B not used (outside scope).
Caveat: the judge was validated earlier on 8B/4B answers; re-checked on 20 sampled long answers (about 16/19 readable rows fine; judge lenient on partial dates and some near-misses, to be quantified in the Phase 3 human sample) and covered again in the Phase 3 human sample.

---

Date: 2026-12-16
Decision: Apply six pre-run fixes before Phase 2: (1) update `docs/analysis_plan.md` §2 to final model digests (`bdbd181c33f2`, `b92b218582c5`) and remove stale 8B/4B sizes; (2) replace repeated-prompt noise-floor control with a lowercased, punctuation-stripped surface-form control (`--skip-surface-control` to disable in `src/answer.py`); (3) define consistency as normalized string match plus agreement of correctness verdicts; (4) fix Holm correction count to 10 comparisons vs `usa`; (5) read `OLLAMA_HOST` dynamically in `src/answer.py`; (6) switch `src/` script defaults to `full_*` outputs and document Phase 2 commands in `README.md`.
Alternatives considered: Keep pilot defaults and hardcoded port `11435`; repeat identical clean prompts despite SQLite prompt-hash caching.
Reason (with evidence or measurement): Prompt-hash caching makes identical-prompt repeats return zero variance; a surface-form control directly isolates casing/punctuation sensitivity from ASR lexical errors. Reading `OLLAMA_HOST` avoids port mismatches between laptop (`11434`) and server (`11435`).
Affects (RQ / phase): Phase 2 full run and Phase 4 analysis.
Frozen plan changed? (yes/no; if yes, tag a new version and say why): Yes (pre-run corrections prior to Phase 2 execution).

Date: 2026-12-19
Decision: Phase 2 full run completed (6 steps, 17:51-19:07 IST): Whisper small + large-v3 on 6,083 clips, scores, answers from qwen3:14b and gemma3:12b, mistral:7b judge, string-F1 judgments. Outputs: outputs/full_*.parquet.
Alternatives considered: none (ran the frozen README commands unchanged).
Reason (with evidence or measurement): 26,544 judgments saved (judge acc 0.635 and string-F1 acc 0.493 pooled over all rows, not an accent-level result). Row counts and duplicate checks are still to be verified before analysis.
Affects (RQ / phase): Phase 2 to Phase 3
Frozen plan changed? (no)

Date: 2026-12-22
Decision: v2 pre-specification (metric validity analysis), written before any per-accent result was viewed. Only pooled counts were seen (flips by ASR x answerer, flip rate by has-word-error, surface control).
Outcome: flip = oracle-correct (mistral verdict) and ASR-answer-incorrect. Unit: (qid, accent, asr_system, answerer). Reverse flips reported, not part of the outcome.
Metric (name provisional): causal flip risk (CFR). Align each transcript to the clean question (jiwer); type each error span (question word, named entity, number/date, other content word, function word, insertion, deletion; spaCy on the reference). For each span, put only that error into the clean question and re-ask; w_type = flip rate of that type minus the primary noise floor. CFR = 1 - product(1 - w_type) over the transcript's errors. Weights are fitted on training folds only.
Noise floor: primary = flip rate on transcripts with no word error; the lowercased/no-punctuation control is reported as an upper bound.
Baselines: WER (capped at 1), KWE, SemDist, and a logistic combination of the three.
Evaluation: AUROC, Brier, calibration error, likelihood-ratio test of each metric against WER alone. 5-fold CV grouped by qid. Transfer: fit on (qwen3:14b, small), test on (gemma3:12b, large-v3), and the reverse.
Accent validity: per-accent AUROC and calibration for every metric; mixed-effects logistic model with a qid random intercept and an accent x metric interaction; Holm correction over 10 comparisons vs usa; cluster bootstrap by qid.
Sensitivity: drop the 2 empty small transcripts (ind_s 423, kenya 338); repeat with f1_correct and ref_in_answer as the correctness definition.
Frozen plan changed? (v1 unchanged; this is an addition, tag v2-prespec)

Correction (2026-12-22): the entry above says "Runtime: Ollama on A100". The hardware was NVIDIA RTX 6000 Ada Generation (48 GB); see docs/run_manifest_phase2.md. Results are unaffected.
