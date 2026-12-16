# Accent Gaps in Spoken Question Answering

Pipeline studying where accent gaps in closed-book spoken QA come from, on the VoiceBench `sd-qa` subset (553 questions x 11 English varieties: aus, gbr, ind_n, ind_s, irl, kenya, nga, nzl, phl, usa, zaf). Clean-text oracle prompts are compared against greedy ASR transcripts (faster-whisper large-v3 and small).

## Models
- ASR: Systran/faster-whisper-large-v3 and Systran/faster-whisper-small (greedy, beam_size=1)
- Answerers (Ollama, think=False, temperature 0, seed 42): qwen3:14b, gemma3:12b
- Judge (Ollama): mistral:7b (6577803aa9a0)

Answerers were chosen from a clean-text bake-off on the 553 typed questions
(judge-correct): gemma3:12b 410, qwen3:14b 409, qwen3:8b 368, gemma3:4b 339.
See docs/decision_log.md.

## Setup
```
conda create -n sqa python=3.10 -y
conda activate sqa
pip install -r requirements.txt
python -m spacy download en_core_web_sm
export OLLAMA_HOST=127.0.0.1:11435   # or default 127.0.0.1:11434
```

## Layout
```
docs/        analysis_plan.md, decision_log.md, rubric.md, data_check.md
prompts/     answer_prompt.txt, judge_prompt.txt
src/         asr.py, scores.py, answer.py, judge.py, sample_g3.py, eval_g3.py
outputs/     judge-selection data (g3*) and clean-text baseline results
download.py  download sd-qa
check.py     verify question alignment across the 11 splits
text_baseline.py   clean-text baseline (553 questions)
```

## Commands

### Phase 1 (Dataset & Clean-Text Baseline)
```
python download.py
python check.py
python text_baseline.py qwen3:14b mistral:7b
python text_baseline.py gemma3:12b mistral:7b
```

### Phase 2 (Full Pipeline: 6,083 Clips x 2 ASR x 2 Answerers)
```
python src/asr.py --mode full --models small large-v3 --compute-type int8_float16 --beam-size 1
python src/scores.py
python src/answer.py --provider ollama --model qwen3:14b
python src/answer.py --provider ollama --model gemma3:12b --append
python src/judge.py --provider ollama --model mistral:7b
python src/judge.py --provider string_f1 --append
```

## Data attribution
Audio and questions come from the sd-qa subset of hlt-lab/voicebench (Apache-2.0), derived from SD-QA (Faisal et al., Findings of EMNLP 2021).
