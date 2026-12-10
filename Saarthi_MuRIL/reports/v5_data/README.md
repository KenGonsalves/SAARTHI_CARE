# V5 synthetic data provenance

V4 inputs and the two requested regression benchmarks remain byte-unchanged. The v5 training file starts with the exact v4 training bytes; validation similarly preserves the entire v4 validation prefix. No model was loaded for predictions, no benchmark predictions were used to select templates, and no training ran during preparation. The data author had repository/audit context; these are developer-authored synthetic fixtures, not independently clinically annotated or real-speaker examples.

| Split | Preserved v4 | New rows | Total | New wording families |
|---|---:|---:|---:|---:|
| Training | 8,749 | 1,457 | 10,206 | 16 |
| Validation | 1,796 | 512 | 2,308 | 7 |
| Fresh v5 holdout | 0 | 200 | 200 | 7 |

The fresh set was frozen before optimization. It has 40 commands per language, 40 SOS positives, 100 explicit SOS hard negatives, and 20 medication-action target cases. It tests five relevant intents rather than all ten. Its 200 commands arise from only seven correlated wording families. The original 100 and v4 280-command sets are now exposed regression tests, not fresh v5 generalization evidence.

## Generation and grouping

Each emergency wording family includes current self distress and current third-party distress positives, paired with explicit denial, past/resolved events, informational questions, reported historical third-party events and fictional scenarios. All five translations and their noise variants stay with the family. The training pool uses ten translated emergency-expression families; validation and fresh holdout each use four separate expression families and distinct status wording.

Medication families cover explicit taken/skipped confirmations, queries about stop/resume/skip/double, stored-regimen lookup and snoozing. Medicine pairs reverse within their owning family. Strength/form qualifiers, half/double/one-tablet amounts, OD/BD/TDS or subah-shaam frequencies and before/after-food timing are annotated. New regimen-change questions consistently use CLARIFY, never a dose-confirmation intent. Legacy advice-label ambiguities are retained and documented rather than silently rewriting references.

Training additions contain 831 emergency contrasts and 626 medication commands. Distinct noise variants include 339 phonetic spellings, 270 spacing changes and 258 dropped-postposition examples, alongside 590 clean rows. Romanized Hindi/Marathi appear in the Hindi-English and Marathi-English groups. These are deterministic ASR-like text perturbations; no empirical claim about actual ASR error distributions is made. Negation words are never dropped by the postposition transform. Duplicate variants are removed within a split before counting.

## Labels and source offsets

The seven original entity types are unchanged. Main entities still annotate the requested medication identity, and DURATION for a snooze; distractors are only auxiliary candidate medicines. Separate verification_entities annotate ACTION, DOSAGE and FREQUENCY. Food-relative timing is a FREQUENCY qualifier. Strength inside a medicine span can also be a DOSAGE span in the separate auxiliary head. Every text/offset pair refers to the original noisy transcript; text is never replaced with a canonical drug name.

An empty verification_entities list is a labeled no-auxiliary-span example. Legacy rows have no such field and must be excluded from auxiliary-head supervision. All 2,169 new training/validation/holdout rows were checked with the pinned MuRIL tokenizer and the existing encode function. All 4,330 auxiliary spans and all main/candidate spans align exactly. Maximum sequence lengths were 49, 47 and 45 tokens respectively, with zero alignment failures.

## Leakage and reproducibility

The builder checks normalized exact text globally across train, validation, fresh holdout and reserved 100/280/older test/challenge files. It also verifies wording-family disjointness and unique IDs. Whole translated/contrast/noise/medicine-pair families are quarantined on near matches. The inherited v4 NearIndex uses normalized full-text and slot-masked lexical comparisons, at most 30 distinct candidates per channel; this is a heuristic, not proof against every semantic paraphrase. It found no new-family witnesses, and no family had to be excluded in this build.

The builder refuses to overwrite a completed manifest or change an already frozen holdout. Data and manifest were locked before the parent training task was notified. The manifest binds actual v4 checkpoint and source data hashes; the holdout sidecar binds its file and catalog hash. Six data tests passed, including generated-artifact checks. See manifest.json, fresh_holdout_frozen.json, tokenizer_alignment.json and near_duplicate_quarantine.json for exact values.
