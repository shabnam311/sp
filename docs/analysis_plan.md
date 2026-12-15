# Pre-Specified Analysis Plan (`v1-frozen`)

**Status:** Frozen (`v1-frozen`, 15 December 2026)  
**Dataset:** VoiceBench `sd-qa` (`hlt-lab/voicebench`, config `sd-qa`), 553 questions × 11 English varieties (`aus`, `gbr`, `ind_n`, `ind_s`, `irl`, `kenya`, `nga`, `nzl`, `phl`, `usa`, `zaf`), 6,083 utterances.

## 1. Research Questions (4-Page Priority Order)

1. **RQ1 (Core):** How much of the accent gap in answer correctness and all-item answer consistency is explained by ASR error, using the clean-text oracle as reference?
2. **RQ3 (Second):** Is an automatic LLM judge a valid substitute for human correctness labels across accents, and do accent gaps survive Prediction-Powered Inference (PPI) correction?
3. **RQ2 (Conditional on full-run flip count):** Controlling for ASR error (`WER`, `KWE`, `SemDist-style`), does accent still predict whether a clean-text-correct item flips to incorrect (mixed-effects logistic regression with item random intercept and `accent × error` interaction)? If flip counts in the full run are too small for adequate power, RQ2 moves to the appendix.

## 2. Frozen Model & Runtime Specification

- **ASR (`faster-whisper==1.2.1`, `ctranslate2==4.9.2`):**
  - Primary: `Systran/faster-whisper-large-v3` (`int8_float16`, CUDA).
  - Error-variance arm: `Systran/faster-whisper-small` (`int8_float16`, CUDA).
  - Decoding: `language="en"`, greedy (`beam_size=1`, `temperature=0.0`), `condition_on_previous_text=False`.
  - **Main input condition:** Feed **raw ASR transcript text** directly to the answering LLMs (lowercased/punctuation-stripped text tested as an explicit ablation).
- **Text normalization (for `WER`, `CER`, `KWE`, `SemDist-style`):** Whisper `EnglishTextNormalizer`.
- **Answering LLMs (Ollama `0.40.22` GGUF, closed-book, text-only, `temperature=0`, `seed=42`, `num_predict=64`):**
  - Primary: `qwen3:8b` (`500a1f067a9f`, 8.2B `Q4_K_M`, `think=False`).
  - Second: `gemma3:4b` (`68ceab7e468a`, 3.9B `Q4_K_M`).
  - Prompt: `prompts/answer_prompt.txt` (`sha256: 65389877B7F2AB48806AF2054AED7776EF6A2E9D73A6B587E719BB02F1D98141`).
- **Frozen Judge (Gate G3 winner, different family from Qwen and Gemma):**
  - Primary judge: `mistral:7b` (`6577803aa9a0`, 7.2B `Q4_K_M`, Mistral family).
  - Prompt: `prompts/judge_prompt.txt` (`sha256: 69785A6C422EA643FBE8A8BF03918BE7EC8FB11ECE16A5989F320377A12E2D14`), paired with `docs/rubric.md`.
  - **Judging protocol:** Normalized exact matches (`exact_match == 1`) are automatically marked correct without calling the judge; only non-exact-match answers go to `mistral:7b`. Never pass audio or accent labels to the judge.

## 3. Metrics & Outcomes

- **ASR error predictors (against clean `prompt`):**
  - `WER` (`jiwer`)
  - `KWE` (content-lemma miss rate over `NOUN`, `PROPN`, `VERB`, `ADJ`, `NUM`, excluding stops and `be`/`have`/`do`; our metric)
  - `SemDist-style` (`1 - cos_sim` with `sentence-transformers/all-MiniLM-L6-v2` on CPU)
  - Auxiliary: `CER`
- **Primary correctness definition:** Normalized exact-match short-circuit + `mistral:7b` Yes/No verdict (validated with human labels + PPI). Sensitivity reported across all three automatic variants: normalized `token_f1 >= 0.5`, normalized exact match, and normalized reference contained in answer.
- **Consistency definition:** All-item semantic/judge equivalence (`speech_answer` vs `text_answer` across all 553 × 11 items), reported alongside normalized string equivalence and a clean-text **noise-floor control** (clean prompt answered twice under perturbed prompt order/seed).

## 4. Gate G3 & PPI Sampling Separation

- **Gate G3 (Judge selection — completed):** Tested on the 100-item stratified set (`outputs/g3_pilot_100_gold.csv`: 30 exact-match, 30 judge-pos non-EM, 40 judge-neg non-EM). `mistral:7b` achieved `0.970` agreement (Wilson 95% CI `[0.915, 0.990]`), $\kappa = 0.911$ (`0.914` pre-rubric-edit), and `0 / 30` exact-match false rejections.
- **PPI / RQ3 calibration set (strictly separate from G3):** The 100 G3 items are used **only** for judge selection and are **never** used for PPI. For RQ3 and PPI, draw a **fresh uniform random sample (~200 items)** from the full-run outputs; two recruited classmates plus the author label a shared ~100-item overlap for inter-annotator agreement (Cohen's $\kappa$ / Krippendorff's $\alpha$). Report Wilson/bootstrap intervals; label per-accent judge validity exploratory (~18 items/accent).

## 5. Statistical Methods

- **RQ1:** Item-level paired bootstrap CIs, McNemar paired tests vs `usa` with Holm correction across the 11 varieties, plus mediation-style decomposition conditioning on `WER`, `KWE`, and `SemDist-style`.
- **RQ3:** Uniform random human sample (~200 items) + inter-rater overlap (~100 items), per-accent exploratory judge error rates, and Prediction-Powered Inference (PPI) CIs.
- **RQ2 (if full-run flip count suffices):** Mixed-effects logistic regression (`item` random intercept) on clean-text-correct items with `WER`/`KWE`/`SemDist-style`, `accent`, and `accent × error`.

## 6. Explicit Deviations from Draft Spec

1. **ASR runtime & weights:** Uses `faster-whisper==1.2.1` CTranslate2 conversions (`Systran/faster-whisper-large-v3` and `Systran/faster-whisper-small`, `int8_float16`) instead of raw `openai/whisper-*` bf16/fp16 weights.
2. **LLM quantization:** Uses Ollama `0.40.22` `Q4_K_M` GGUFs (`qwen3:8b`, `gemma3:4b`, `mistral:7b`) rather than HuggingFace bf16 checkpoints.
3. **SemDist-style encoder:** Uses `all-MiniLM-L6-v2` rather than the exact encoder in Kim et al. (Interspeech 2021).
4. **KWE:** Content-lemma miss rate is our own auxiliary metric, labeled as ours.
5. **Judge prompt:** `prompts/judge_prompt.txt` is adapted from VoiceBench's SD-QA prompt (with two grading-rule sentences covering TyDi-QA span truncation and partial dates).
6. **Speaker metadata:** VoiceBench's release lacks speaker IDs; `ffaisal93/SD-QA` metadata (`docs/data_check.md`) shows accent is confounded with 8–28 speakers per variety, so speaker-cluster analysis is omitted from the main text and noted in Limitations.
