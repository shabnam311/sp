# Pre-Specified Analysis Plan (Draft — Pre-Freeze)

**Status:** Draft (tag `v1-frozen` once Phase 1 Gates G1–G3 pass)  
**Dataset:** VoiceBench `sd-qa` (`hlt-lab/voicebench`, config `sd-qa`), 553 questions × 11 English varieties (`aus`, `gbr`, `ind_n`, `ind_s`, `irl`, `kenya`, `nga`, `nzl`, `phl`, `usa`, `zaf`), 6,083 utterances.

## 1. Research Questions (4-Page Priority Order)

1. **RQ1 (Core):** How much of the accent gap in answer correctness and all-item answer consistency is explained by ASR error, using the clean-text oracle as reference?
2. **RQ3 (Second):** Is an automatic LLM judge a valid substitute for human correctness labels across accents, and do accent gaps survive Prediction-Powered Inference (PPI) correction?
3. **RQ2 (Conditional on Gate G2):** Controlling for ASR error (`WER`, `KWE`, `SemDist`), does accent still predict whether a clean-text-correct item flips to incorrect (mixed-effects logistic regression with item random intercept and `accent × error` interaction)?

## 2. Frozen Model & Runtime Spec

- **ASR (`faster-whisper==1.2.1`, `ctranslate2==4.9.2`):**
  - Primary: `Systran/faster-whisper-large-v3` (`int8_float16`, CUDA).
  - Error-variance arm: `Systran/faster-whisper-small` (`int8_float16`, CUDA).
  - Decoding: `language="en"`, greedy (`beam_size=1`, `temperature=0.0`), `condition_on_previous_text=False`. Feed **raw ASR output** to answering LLMs (lowercased/punctuation-stripped text tested as an ablation).
- **Text normalization (for WER/CER/KWE/SemDist):** Whisper `EnglishTextNormalizer`.
- **Answering LLMs (Ollama `0.40.22` GGUF, closed-book, text-only, `temperature=0`, `seed=42`, `num_predict=64`):**
  - Primary: `qwen3:8b` (ID `500a1f067a9f`, 8.2B `Q4_K_M`, `think=False`).
  - Second: `gemma3:4b` (ID `68ceab7e468a`, 3.9B `Q4_K_M`).
  - Conditional third (`Qwen/Qwen3-4B-Instruct-2507`): **not added**, because both primary models passed Gate G1 on `token_f1 >= 0.5` (`242/553` and `203/553`), though judge/EM scores were lower.
- **Judges (selected after Gate G3):**
  - **Primary reported judge:** Open-weight model from a **different family** than Qwen and Gemma (candidate G3 test: e.g., `phi4-mini`, `mistral:7b`, or `llama3.1:8b`), chosen strictly by Gate G3 performance.
  - **Cross-check judge:** Gemini API free tier (pinned Flash model ID; save all raw responses; send only public TyDi-QA text, never rater data).
  - **Judging protocol:** Normalized exact matches (`exact_match == 1`) are automatically marked correct without calling the judge; only non-exact-match answers go to the judge. Never pass audio or accent labels to the judge. Note in the judge rubric that reference strings may contain TyDi-QA truncation or minor typos.

## 3. Metrics & Outcomes

- **ASR error predictors (against clean `prompt`):**
  - `WER` (`jiwer`)
  - `KWE` (content-lemma miss rate over `NOUN`, `PROPN`, `VERB`, `ADJ`, `NUM`, excluding stops and `be`/`have`/`do`)
  - `SemDist` (`1 - cos_sim` with `all-MiniLM-L6-v2` on CPU)
  - Auxiliary: `CER`
- **Correctness (all reported):**
  1. Primary LLM judge (with human validation + PPI)
  2. Normalized token F1 $\ge$ 0.5 (primary automatic metric)
  3. Normalized exact match
  4. Normalized reference contained in answer
  - **RQ2 primary definition:** Pre-specified as **primary LLM judge** (or `token_f1 >= 0.5` if sensitivity check is compared; both reported, primary fixed before Phase 2).
- **All-item consistency:** Report both normalized string equivalence and judge-equivalence (`same_fact`) over all 553 × 11 items, alongside a clean-text **noise-floor control** (clean prompt answered twice under perturbed prompt order/seed).

## 4. Go/No-Go Gates (Phase 1)

| Gate | Criterion | Action if failed |
|---|---|---|
| **G1** | Clean-text correct items per LLM ($\approx 150+$ on primary automatic metric `token_f1 >= 0.5`) | Add `Qwen/Qwen3-4B-Instruct-2507` if both fall below ~150. *(Passed: 242 and 203.)* |
| **G2** | Clean-text-correct items flipped by ASR on **full 553-question** run (especially `small`) | If too few, move RQ2 to appendix and frame main paper around RQ1 + RQ3 / null result. *(9-item pilot is too small to judge power; evaluate after Phase 2.)* |
| **G3** | **100 hand-labeled items** (~30 exact-match, ~30 judge-pos, ~40 judge-neg): **Cohen's $\kappa \ge 0.7$** and **$< 10\%$ false rejection on exact matches** | Switch or revise judge rubric once, then re-test before `v1-frozen`. |

## 5. Statistical Methods

- **RQ1:** Item-level paired bootstrap CIs, McNemar paired tests vs `usa` with Holm correction across the 11 varieties, plus mediation-style comparison conditioning on `WER`, `KWE`, and `SemDist`.
- **RQ3:** Stratified human labeling (`accent × judge_verdict × WER bin`), inter-annotator agreement (Cohen's $\kappa$ / Krippendorff's $\alpha$), per-accent judge error rates, judge-vs-judge agreement (open-weight vs Gemini), and Prediction-Powered Inference (PPI) CIs.
- **RQ2 (if G2 passes):** Mixed-effects logistic regression (`item` random intercept) on clean-text-correct items with `WER`/`KWE`/`SemDist`, `accent`, and `accent × error`.
- **Speaker metadata note:** VoiceBench's release lacks speaker IDs; `ffaisal93/SD-QA` metadata maps 551/553 questions to 8–28 speakers per accent (`data_check.md`), so speaker-clustered sensitivity checks go in the appendix and accent–speaker confounding is stated in Limitations.
