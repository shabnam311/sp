# Accent Gaps in Spoken Question Answering

Evaluation pipeline studying where accent gaps in closed-book spoken QA come from on the **VoiceBench `sd-qa`** subset (553 questions across 11 English varieties: `aus`, `gbr`, `ind_n`, `ind_s`, `irl`, `kenya`, `nga`, `nzl`, `phl`, `usa`, `zaf`), comparing clean-text oracle prompts against greedy ASR transcripts (`Systran/faster-whisper-large-v3` and `Systran/faster-whisper-small`).

## Environment Setup

```bat
conda create -n sqa python=3.10 -y
conda activate sqa
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Optional environment variable to keep Hugging Face caches on `D:`:
```bat
set HF_HOME=D:\hf_cache
```

## Repository Layout

```text
README.md
requirements.txt
LICENSE
docs/
  analysis_plan.md        # Frozen analysis plan (tagged v1-frozen)
  decision_log.md         # Dated log of design and gate decisions
  rubric.md               # Human annotation & judge grading rubric
  data_check.md           # Alignment & SD-QA speaker metadata check
prompts/
  answer_prompt.txt       # Closed-book short-answer prompt
  judge_prompt.txt        # Adapted from VoiceBench SD-QA Yes/No judge prompt
src/
  asr.py                  # Batch / resumable faster-whisper runner (greedy, beam_size=1)
  scores.py               # WER, CER, KWE (ours), SemDist-style scoring
  answer.py               # Multi-provider / Ollama answerer with SQLite cache
  judge.py                # Multi-provider / Ollama / token-F1 judge
  sample_g3.py            # Stratified 100-item Gate G3 sampler
  eval_g3.py              # Gate G3 judge benchmark script
outputs/
  g3/                     # Judge-selection evaluation CSVs (phi4-mini, mistral:7b, llama3.2:3b)
  g3_pilot_100_gold.csv   # 100 human-labeled items used for Gate G3 judge selection
  g3_pilot_100_key.csv    # Strata & metric key for the G3 sample
download.py               # Download VoiceBench sd-qa locally
check.py                  # Verify question alignment across all 11 splits
pilot_asr.py              # Phase 1 greedy ASR pilot (99 clips)
pilot_scores.py           # Phase 1 error metrics on pilot transcripts
text_baseline.py          # Phase 1 clean-text baseline (553 questions)
pilot_answer.py           # Phase 1 ASR vs clean-text pilot
```

## Phase 1 Commands

1. **Download and verify dataset alignment:**
   ```bat
   python download.py
   python check.py
   ```
2. **Clean-text oracle baseline (553 questions):**
   ```bat
   python text_baseline.py qwen3:8b mistral:7b
   python text_baseline.py gemma3:4b mistral:7b
   ```
3. **Greedy ASR pilot (99 clips = 9 questions x 11 accents) & error scores:**
   ```bat
   python pilot_asr.py small cuda
   python pilot_asr.py large-v3 cuda
   python pilot_scores.py
   ```

## Data Attribution

- Audio and questions come from the `sd-qa` subset of `hlt-lab/voicebench` (Apache-2.0), derived from SD-QA (Faisal et al., Findings of EMNLP 2021).
