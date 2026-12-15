# Pre-Specified Analysis Plan (Draft — Pre-Freeze)

**Status:** Draft (tag `v1-frozen` once Gate G3 judge selection is complete)  
**Dataset:** VoiceBench `sd-qa` (`hlt-lab/voicebench`, config `sd-qa`), 553 questions × 11 English varieties (`aus`, `gbr`, `ind_n`, `ind_s`, `irl`, `kenya`, `nga`, `nzl`, `phl`, `usa`, `zaf`), 6,083 utterances.

## 1. Research Questions (4-Page Priority Order)

1. **RQ1 (Core):** How much of the accent gap in answer correctness and all-item answer consistency is explained by ASR error, using the clean-text oracle as reference?
2. **RQ3 (Second):** Is an automatic LLM judge a valid substitute for human correctness labels across accents, and do accent gaps survive Prediction-Powered Inference (PPI) correction?
3. **RQ2 (Conditional on full-run flip count):** Controlling for ASR error (`WER`, `KWE`, `SemDist`), does accent still predict whether a clean-text-correct item flips to incorrect (mixed-effects logistic regression with item random intercept and `accent × error` interaction)? If flip counts in the full run are too small for adequate power, RQ2 moves to the appendix.

## 2. Model & Runtime Specification

- **ASR (`faster-whisper==1.2.1`, `ctranslate2==4.9.2`):**
  - Primary: `Systran/faster-whisper-large-v3` (`int8_float16`, CUDA).
  - Error-variance arm: `Systran/faster-whisper-small` (`int8_float16`, CUDA).
  - Decoding: `language="en"`, greedy (`beam_size=1`, `temperature=0.0`), `condition_on_previous_text=False`.
  - **Main input condition:** Feed **raw ASR transcript text** directly to the answering LLMs (lowercased/punctuation-stripped text tested as an explicit ablation).
- **Text normalization (for `WER`, `CER`, `KWE`, `SemDist`):** Whisper `EnglishTextNormalizer`.
- **Answering LLMs (Ollama `0.40.22` GGUF, closed-book, text-only, `temperature=0`, `seed=42`, `num_predict=64`):**
  - Primary: `qwen3:8b` (`500a1f067a9f`, 8.2B `Q4_K_M`, `think=False`).
  - Second: `gemma3:4b` (`68ceab7e468a`, 3.9B `Q4_K_M`).
- **Judges (selected via Gate G3 before freezing):**
  - **Primary reported judge:** Open-weight model from a different family than Qwen and Gemma (chosen from Gate G3 evaluation on the 100-item human-labeled set, `outputs/g3_pilot_100_gold.csv`).
  - **Cross-check judge:** Gemini API free tier (pinned Flash model ID; save all raw responses; send only public TyDi-QA text, never rater data).
  - **Judging protocol:** Normalized exact matches (`exact_match == 1`) are automatically marked correct without calling the judge; only non-exact-match answers go to the judge using `prompts/judge_prompt.txt` (`docs/rubric.md`). Never pass audio or accent labels to the judge.

## 3. Metrics & Outcomes

- **ASR error predictors (against clean `prompt`):** `WER` (`jiwer`), `KWE` (content-lemma miss rate over `NOUN`, `PROPN`, `VERB`, `ADJ`, `NUM`, excluding stops and `be`/`have`/`do`), `SemDist` (`1 - cos_sim` with `all-MiniLM-L6-v2` on CPU), plus auxiliary `CER`.
- **Primary correctness definition:** Primary LLM judge verdict (with normalized exact-match short-circuit and human validation via PPI). Sensitivity reported across all three automatic variants: normalized `token_f1 >= 0.5`, normalized exact match, and normalized reference contained in answer.
- **Consistency definition:** All-item semantic/judge equivalence (`speech_answer` vs `text_answer` across all 553 × 11 items), reported alongside normalized string equivalence and a clean-text **noise-floor control** (clean prompt answered twice under perturbed prompt order/seed).

## 4. Gate G3 (Only Pre-Run Gate)

- **G3 (Judge validity):** On 100 stratified hand-labeled items (`30` exact-match, `30` judge-positive non-EM, `40` judge-negative non-EM in `outputs/g3_pilot_100_gold.csv`), target **Cohen's $\kappa \ge 0.7$** and **$< 10\%$ false rejection on exact matches**. If none reaches `0.7`, select the highest-$\kappa$ judge and rely on PPI intervals.

## 5. Statistical Methods

- **RQ1:** Item-level paired bootstrap CIs, McNemar paired tests vs `usa` with Holm correction across the 11 varieties, plus mediation-style decomposition conditioning on `WER`, `KWE`, and `SemDist`.
- **RQ3:** Stratified human labeling (`accent × judge_verdict × WER bin`), two-classmate + author overlap subset (~100 items) for inter-annotator agreement (Cohen's $\kappa$ / Krippendorff's $\alpha$), per-accent judge error rates, open-weight vs Gemini agreement, and Prediction-Powered Inference (PPI) CIs.
- **RQ2 (if full-run flip count suffices):** Mixed-effects logistic regression (`item` random intercept) on clean-text-correct items with `WER`/`KWE`/`SemDist`, `accent`, and `accent × error`.
- **Limitations:** Accent is confounded with speaker and recording setup (speaker-cluster checks omitted from the main text); SD-QA is read speech; closed-book factual QA is challenging for 4–8B models.
