# Frozen v5 holdout diagnosis

The audit binds predictions to all 200 reference IDs and exact command texts. No references were relabelled.

| Intent | Gold | Predicted | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| CLARIFY | 20 | 20 | 95.0% | 95.0% | 95.0% |
| MEDICATION_LOOKUP | 20 | 5 | 80.0% | 20.0% | 32.0% |
| MEDICATION_SNOOZE | 0 | 2 | 0.0% | 0.0% | 0.0% |
| MEDICATION_TAKEN | 20 | 33 | 60.6% | 100.0% | 75.5% |
| OUT_OF_SCOPE | 100 | 91 | 100.0% | 91.0% | 95.3% |
| SOS_REQUEST | 40 | 46 | 87.0% | 100.0% | 93.0% |
| WELLNESS_REPORT | 0 | 3 | 0.0% | 0.0% | 0.0% |

The five supported intents account for 200 rows, of which OUT_OF_SCOPE and SOS_REQUEST account for 140. End-to-end accuracy is 160/200 and intent accuracy is 174/200. Union-label macro F1 averages seven classes, including two unsupported predicted classes (MEDICATION_SNOOZE and WELLNESS_REPORT) with zero F1. Supported-label-only macro F1 would be 78.16%; the official score remains the unchanged 55.83%.

Medication lookup is not rare in training: 1,053 training and 251 validation examples. The failure is a novel wording-family/generalization problem, compounded by qualifier/target decoding, rather than proof of low class counts alone. Thirteen of 20 lookups become MEDICATION_TAKEN, two SNOOZE and one CLARIFY.

The 15 disjoint wrong-identity commands divide into 14 dosage/frequency false positives and one retained distractor. Zero have missed/truncated unseen brands as their primary wrong-identity cause. Missing/truncated gold spans are separately recorded; they can coexist with a spurious qualifier. V5 has no fuzzy gazetteer, so the distractor is not a fuzzy substitution: the target-selection policy bypasses LOOKUP and CLARIFY.

Among these 15 wrong-identity commands, 7 also omit the true medicine completely.

| ID | Language | Wrong predicted medicine text | Primary cause |
|---|---|---|---|
| v5/fresh_holdout/medication_01/hi/med/00/clean | hi | OD | b_non_drug_qualifier_tagged_as_medicine |
| v5/fresh_holdout/medication_01/hi/med/01/clean | hi | आधी गोली; OD | b_non_drug_qualifier_tagged_as_medicine |
| v5/fresh_holdout/medication_01/mr/med/01/clean | mr | OD | b_non_drug_qualifier_tagged_as_medicine |
| v5/fresh_holdout/medication_01/mr/med/02/clean | mr | एक गोळी | b_non_drug_qualifier_tagged_as_medicine |
| v5/fresh_holdout/medication_01/mr/med/03/clean | mr | सकाळ संध्याकाळ | b_non_drug_qualifier_tagged_as_medicine |
| v5/fresh_holdout/medication_01/hi-en/med/01/clean | hi-en | Jevrulon 500 mg tablet | c_wrong_target_retained |
| v5/fresh_holdout/medication_02/en/med/00/clean | en | OD | b_non_drug_qualifier_tagged_as_medicine |
| v5/fresh_holdout/medication_02/en/med/01/clean | en | OD | b_non_drug_qualifier_tagged_as_medicine |
| v5/fresh_holdout/medication_02/hi/med/00/clean | hi | OD | b_non_drug_qualifier_tagged_as_medicine |
| v5/fresh_holdout/medication_02/hi/med/01/clean | hi | OD | b_non_drug_qualifier_tagged_as_medicine |
| v5/fresh_holdout/medication_02/hi-en/med/00/clean | hi-en | OD | b_non_drug_qualifier_tagged_as_medicine |
| v5/fresh_holdout/medication_02/hi-en/med/01/clean | hi-en | OD | b_non_drug_qualifier_tagged_as_medicine |
| v5/fresh_holdout/medication_02/mr-en/med/00/clean | mr-en | OD | b_non_drug_qualifier_tagged_as_medicine |
| v5/fresh_holdout/medication_02/mr-en/med/01/clean | mr-en | OD | b_non_drug_qualifier_tagged_as_medicine |
| v5/fresh_holdout/medication_02/mr-en/med/02/clean | mr-en | BD | b_non_drug_qualifier_tagged_as_medicine |

Complete commands, intents, expected/predicted text and character offsets are in `wrong_medicine_cases.csv`. All failures are in the original v5 evaluation CSV. The old 200 is now a development-exposed regression.
