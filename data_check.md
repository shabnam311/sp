# Day 1 Data & Metadata Check (`data_check.md`)

Checked on: 2026-12-05
Dataset: `hlt-lab/voicebench` config `sd-qa` (cached locally at `D:/sp/sdqa_dataset`)

## 1. Split Alignment Check

All 11 splits (`aus`, `gbr`, `ind_n`, `ind_s`, `irl`, `kenya`, `nga`, `nzl`, `phl`, `usa`, `zaf`) contain **553** rows (`6,083` clips total).

| Split | Rows | Prompt mismatches vs `usa` | Reference mismatches vs `usa` |
|---|---:|---:|---:|
| `aus` | 553 | 0 | 0 |
| `gbr` | 553 | 0 | 0 |
| `ind_n` | 553 | 0 | 0 |
| `ind_s` | 553 | 0 | 0 |
| `irl` | 553 | 0 | 0 |
| `kenya` | 553 | 0 | 0 |
| `nga` | 553 | 0 | 0 |
| `nzl` | 553 | 0 | 0 |
| `phl` | 553 | 0 | 0 |
| `usa` | 553 | 0 | 0 |
| `zaf` | 553 | 0 | 0 |

**Conclusion:** Row index `0..552` is 100% aligned across all 11 splits for both `prompt` and `reference`. We can safely use the row index as `qid`.

## 2. Audio Decoding Note

With `datasets==5.0.0`, default `Audio(decode=True)` raises `ImportError: To support decoding audio data, please install 'torchcodec'`.
In the `sqa` environment, we avoid this by either pinning `datasets<4.0` (e.g., `3.6.0`) with `soundfile`/`librosa`, or decoding raw bytes from `Audio(decode=False)` via `soundfile` + `librosa`.

## 3. Original SD-QA Repo Speaker Metadata Check (Idea D)

Checked `https://github.com/ffaisal93/SD-QA`:
- Files `asr_metadata/test/asr_output_with_metadata_eng.csv` and `asr_metadata/dev/asr_output_with_metadata_eng.csv` (downloaded to `outputs/sdqa_orig_test_meta.csv` and `outputs/sdqa_orig_dev_meta.csv`) contain per-clip speaker and recording metadata:
  - `example_id`, `region`, `gold`, `user_id`, `gender`, `age`, `device`, `lang_spoken`, `mother_tongue`, `audio_file`, `wer`, `p_f1`, `min_f1`
- Matching normalized `gold` text (lowercased, punctuation stripped) against the 553 VoiceBench `prompt` strings:
  - **263** questions match SD-QA `test`
  - **288** questions match SD-QA `dev`
  - **0** overlap between `test` and `dev`
  - **551 / 553 (99.6%)** questions match cleanly to per-clip `user_id` across all 11 regions.
  - **2** questions did not exact-match `gold` text (`qid 256`: `"What's the meaning of BCE"`, `qid 338`: `"What is the largest ship ever built?"`).

### Unique `user_id` counts across the 551 matched questions

| Region | Matched questions | Unique `user_id`s |
|---|---:|---:|
| `aus` | 551 | 9 |
| `gbr` | 551 | 9 |
| `ind_n` | 551 | 10 |
| `ind_s` | 551 | 9 |
| `irl` | 551 | 8 |
| `kenya` | 551 | 28 |
| `nga` | 551 | 11 |
| `nzl` | 551 | 11 |
| `phl` | 551 | 8 |
| `usa` | 551 | 9 |
| `zaf` | 551 | 12 |

**Conclusion for Idea D:** Per-clip speaker IDs (`user_id`) **do exist** for 551/553 questions (and each accent only has 8–28 speakers, 4–7 in `test` alone), confirming both the speaker-accent confound and the feasibility of fitting a mixed-effects model with a speaker random intercept in Phase 4.
