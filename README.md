# Accent Gaps in Spoken Question Answering

Evaluation pipeline studying where accent gaps in closed-book spoken QA come from on the **VoiceBench `sd-qa`** subset (553 questions across 11 English varieties: `aus`, `gbr`, `ind_n`, `ind_s`, `irl`, `kenya`, `nga`, `nzl`, `phl`, `usa`, `zaf`), comparing clean-text oracle prompts against greedy ASR transcripts (`whisper-large-v3` and `whisper-small`).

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
  analysis_plan.md        # Pre-specified analysis plan (to be tagged v1-frozen)
  decision_log.md         # Dated log of design and gate decisions
prompts/
  answer_prompt.txt       # Closed-book short-answer prompt
  judge_prompt.txt        # VoiceBench SD-QA Yes/No judge prompt
src/
  asr.py                  # Batch / resumable faster-whisper runner
  scores.py               # WER, CER, KWE, SemDist scoring
  answer.py               # Multi-provider / Ollama answerer with SQLite cache
  judge.py                # Multi-provider / Ollama / token-F1 judge
download.py               # Download VoiceBench sd-qa locally
check.py                  # Verify question alignment across all 11 splits
pilot_asr.py              # Phase 1 greedy ASR pilot (99 clips)
pilot_scores.py           # Phase 1 error metrics on pilot transcripts
text_baseline.py          # Phase 1 clean-text baseline (553 questions)
pilot_answer.py           # Phase 1 ASR vs clean-text answering & Gate G2 check
data_check.md             # Alignment & SD-QA speaker metadata check
```

## Phase 1 Commands

1. **Download and verify dataset alignment:**
   ```bat
   python download.py
   python check.py
   ```
2. **Clean-text oracle baseline (Gate G1, 553 questions):**
   ```bat
   python text_baseline.py qwen3:8b <JUDGE_MODEL>
   ollama pull gemma3:4b
   python text_baseline.py gemma3:4b <JUDGE_MODEL>
   ```
3. **Greedy ASR pilot (99 clips = 9 questions x 11 accents) & error scores:**
   ```bat
   python pilot_asr.py small cuda
   python pilot_asr.py large-v3 cuda
   python pilot_scores.py
   ```
4. **ASR vs clean-text pilot & Gate G2 check:**
   ```bat
   python pilot_answer.py qwen3:8b <JUDGE_MODEL>
   python pilot_answer.py gemma3:4b <JUDGE_MODEL>
   ```

## Data Attribution

- Audio and questions come from the `sd-qa` subset of `hlt-lab/voicebench` (Apache-2.0), derived from SD-QA (Faisal et al., Findings of EMNLP 2021).
