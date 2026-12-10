# v4 data preparation and provenance

The actual v3 training split and validation split remain unchanged. Their exact original bytes are prefixes of the v4 copies. No model predictions were generated during this data-preparation task, and no fresh-holdout result was available during authoring or filtering.

| Split | Original v3 rows | Accepted supplement | New targeted rows | Total |
|---|---:|---:|---:|---:|
| Train | 6,404 | 1,785 | 560 | 8,749 |
| Validation | 1,486 | 0 | 310 | 1,796 |
| Fresh holdout | 0 | 0 | 280 | 280 |

The supplied adjacent `Saarthi_training_expansion/build.py` was run against this project, producing 2,425 rows at `../Saarthi_training_expansion/generated_for_v4.jsonl`. The accepted supplement preserves its gold labels and texts while adding exact medicine-candidate spans and explicit cross-language wording-family metadata. Entire family 02 (320 rows) was excluded for sharing the clause “The skipped entry belongs to MEDICINE” with original v3 validation. Entire family 04 (320 rows) was excluded for a Hindi shared clause with regression command `release-036`. Every translation, medicine substitution and reversed medicine pair in each excluded family was removed together.

The 560 additional training commands cover complete wellness clauses (240), retained dates/times (80), medicine suffix/action boundaries (80), medicine/time/duration separation (40), historical versus current distress (40), dosage advice (40), and uncertain dose recording (40). The 310 new validation commands use nine separate wording families; all five language groups are represented in both additions.

The fresh holdout was reserved before tuning: 280 commands, 14 wording families, 56 commands per language, all ten intents. It contains 60 hard multi-medicine target cases, 60 SOS positives and 60 explicit SOS negatives. Its families were authored by a separate agent without reading benchmark references or predictions; the data constructor then assigned fresh surface pools. One initially authored location family shared a clause with legacy validation and was rewritten across all five translations before the freeze. The revision is documented in `pre_freeze_authoring_revision.json`.

The independent freeze is `data_v4/fresh_holdout_frozen.json`, timestamped `2026-12-09T16:46:27.350535+00:00`. Fresh holdout SHA-256:

`1b89842c09653931d594c4ad354abd28d3d994deb0f636178f81a0c2d2c5f8cc`

No fresh holdout bytes changed after that freeze. The clause-overlap detector was subsequently strengthened before training, which excluded the two supplement families while leaving the frozen holdout unchanged. Training only began after the final manifest and alignment checks were complete.

Normalized exact-text intersections are zero across train, validation and fresh holdout, and zero against the original test, challenge, novel-test and 100-command regression references. Exact matching is independent of the language label. Near matching checks same-language normalized text and slot-masked wording; a normalized token SequenceMatcher ratio of 0.90 for text, 0.84 for masked wording, or six contiguous matching tokens covering at least 45% of the shorter wording triggers family quarantine. Comparisons require at least six tokens and a length ratio of 0.65. Indexed retrieval compares up to 30 strongest distinct candidates per channel. This is a documented lexical/structural heuristic, not proof against every semantic paraphrase. It found no residual new-family witnesses and no legacy train/validation witnesses under these rules. All translated variants authored here share one family ID, rather than being independently assigned to splits.

All 2,935 new training, validation and fresh-holdout rows were encoded with the pinned MuRIL tokenizer using the existing project's `encode` and auxiliary candidate alignment code. Every gold span and medicine candidate recovered exactly from WordPiece character offsets; maximum sequence length was 47 tokens, with zero alignment failures. Results are in `tokenizer_alignment.json`. Five data-contract tests cover immutable prefixes, hashes, grouped quarantine, language-independent exact matching, index deduplication, and span slicing. The v4 reviewer also ran the broader 28-test suite.

Five original v3 training rows contain a distractor candidate overlapping a non-medicine gold entity, such as a TIME token. They are documented in `legacy_candidate_conflicts.json`; raw copied rows are unchanged. The trainer separately excludes conflicting auxiliary supervision in memory and reports its own counts.

New annotation policy includes full medicine names/strength/forms, complete wellness clauses, separate date/time/duration spans, Hindi “बजे” inside time spans, and connecting prepositions outside time spans. Action commands annotate only the requested medicine; OUT_OF_SCOPE commands carry no actionable entities. The audited 100 commands are a development-informed regression set, kept separate from fresh-holdout reporting and never inserted into training or used for epoch selection.

All new data are synthetic. `synthetic_profile_id` records authoring-family provenance, not an actual speaker. There are no recorded speakers or real-speaker identities, so speaker independence and real-world safety cannot be inferred from these splits.

Primary artifacts: `data_v4/manifest.json`, `data_v4/*_additions.jsonl`, `near_duplicate_quarantine.json`, `legacy_candidate_conflicts.json`, `tokenizer_alignment.json`, `pre_freeze_authoring_revision.json`, and `supplement_generation.log`.
