# Annotation & Judging Rubric

**Task:** Given a **Question**, a **Reference answer** (from TyDi QA / VoiceBench `sd-qa`), and a **Candidate answer**, mark **`1` (Correct)** or **`0` (Incorrect)**.

Raters never see the speaker's accent, the audio, the ASR model, or any automatic judge's verdict.

---

## Rules

1. **Mark `1` (Correct)** if the candidate states the same core fact as the reference without contradicting it:
   - Different wording or extra true context is fine (e.g., `"Greek words for copper and stone."` for the Greek etymology of *Chalcolithic*).
   - **Partial dates & broader/sub-part answers are `1`** if they give the true core fact and do not contradict the reference (e.g., year-only `"1925"` for `"29 October 1925"`, `"November 2004"` for `"November 21, 2004"`, `"Tuba"` for `"contrabass tuba"`, `"Medford, Massachusetts"` for `"Medford and Somerville, Massachusetts"`).
   - **Truncated or typo-ridden references:** References are extracted from Wikipedia spans and occasionally contain cut-off characters or spacing typos (e.g., `"anuary4, 2015"`, `"Nineteenth Amendment (Amendment XIX"`). Judge factual equivalence to the intended reference, not string formatting.
2. **Mark `0` (Incorrect)** if the candidate:
   - Gives a different year, number, person, entity, or place (e.g., `"1938"` vs `"2003"`, `"Eleven seasons"` vs `"twelve"`).
   - Answers the wrong unit or misses the question's target (e.g., `"Approximately 10 hours"` vs `"five games"`).
   - Contradicts the reference or declines to commit to an answer.

---

## Worked Examples

| Question | Reference | Candidate | Label | Reason |
|---|---|---|---|---|
| When was Wrestle Kingdom 9? | `anuary4, 2015` | `January 4, 2015.` | **`1`** | Same fact; reference has a leading truncation typo. |
| When was the Royal Observer Corps established? | `29 October 1925` | `1925` | **`1`** | Accurate year-only partial date, non-contradictory. |
| Where is Tufts University? | `Medford and Somerville, Massachusetts` | `Medford, Massachusetts` | **`1`** | Accurate non-contradictory campus location. |
| How long is Legacy of Kain? | `five games` | `Approximately 10 hours.` | **`0`** | Wrong unit/fact (playtime instead of number of games). |
| When did Stephen Todd Alford become head coach at UCLA? | `March 30, 2013` | `2003` | **`0`** | Wrong year (`2003` vs `2013`). |
