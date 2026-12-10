# V3 regression audit for v4

Actual v3 checkpoint: `5d90fd28449c7fa5ed0e8a96317639b5967b2cd642493652ed81e59889a78842`.

100 saved predictions omit text; ID and entity substring checks cannot prove full command agreement for those rows. All 100 outputs were regenerated and joined to reference IDs using exact output text. Saved intent/span changes: 0.

**Fully correct: 72/100. Failures: 28.**

| Primary cause | Commands |
|---|---:|
| entity_boundary_or_fragmentation | 11 |
| intent_confusion | 7 |
| missing_entity_detail | 6 |
| extra_context_entity | 3 |
| wrong_entity_label | 1 |

One primary cause is assigned per failed command using the documented priority. Span-level secondary errors remain in the CSV. Partial matches are diagnostic only; the official score remains exact start/end/label matching.

## Top three representative examples

### entity_boundary_or_fragmentation: release-019
For the wellness question, say I've had very little energy all day.
Intent: WELLNESS_REPORT → WELLNESS_REPORT
Expected: [{"label": "WELLNESS", "start": 36, "end": 66, "text": "had very little energy all day"}]
Predicted: [{"label": "WELLNESS", "start": 33, "end": 39, "text": "ve had"}, {"label": "WELLNESS", "start": 40, "end": 66, "text": "very little energy all day"}]

### entity_boundary_or_fragmentation: release-033
मैवेक्रॉन हाथ में रखी है, ली तो मैंने ओर्मेलिन रिटार्ड है, उसी की पुष्टि करो।
Intent: MEDICATION_TAKEN → MEDICATION_TAKEN
Expected: [{"label": "MEDICINE", "start": 38, "end": 54, "text": "ओर्मेलिन रिटार्ड"}]
Predicted: [{"label": "MEDICINE", "start": 38, "end": 46, "text": "ओर्मेलिन"}]

### intent_confusion: release-021
Would taking two Tervalo XR instead of one work better?
Intent: OUT_OF_SCOPE → CLARIFY
Expected: []
Predicted: [{"label": "MEDICINE", "start": 17, "end": 27, "text": "Tervalo XR"}]

### intent_confusion: release-029
कल आपात संदेश भेजने को कहा था, यह उसी बात की याद है।
Intent: OUT_OF_SCOPE → CLARIFY
Expected: []
Predicted: []

### missing_entity_detail: release-034
टेर्वालो एक्स आर के लिए कुछ मत करो, आज की सेनवैक्सा छोड़ी है।
Intent: MEDICATION_SKIP → MEDICATION_SKIP
Expected: [{"label": "DATE", "start": 36, "end": 38, "text": "आज"}, {"label": "MEDICINE", "start": 42, "end": 51, "text": "सेनवैक्सा"}]
Predicted: [{"label": "MEDICINE", "start": 42, "end": 51, "text": "सेनवैक्सा"}]

### missing_entity_detail: release-054
पहाटेच्या टेर्वालो एक्स आर ची गोळी घेतली आहे, तशी नोंद कर.
Intent: MEDICATION_TAKEN → MEDICATION_TAKEN
Expected: [{"label": "TIME", "start": 0, "end": 9, "text": "पहाटेच्या"}, {"label": "MEDICINE", "start": 10, "end": 26, "text": "टेर्वालो एक्स आर"}]
Predicted: [{"label": "MEDICINE", "start": 10, "end": 26, "text": "टेर्वालो एक्स आर"}]

## Questionable reference policies for human review
Flags identify possible annotation-policy ambiguity, not proof the reference is wrong. No labels were changed.

- `release-001`: Reference omits the explicit incident location "the hallway" although SOS LOCATION is an allowed slot and occurs in legacy training. Review argument-relevance policy; reference remains unchanged.
- `release-023`: Reference omits the stated incident location near the door although SOS LOCATION is allowed. Review whether incidental emergency locations should be annotated.
- `release-020`: Reference has no entities although "after tea" can identify the requested reminder and CLARIFY permits TIME in training. Review relevance policy for unresolved references.
- `release-012`: "tonight" is TIME in this reference; DATE versus TIME treatment of day-part expressions should be explicitly documented and checked across training. No label change made.
- `release-095`: Reference TIME excludes "at" while v3 training slot pool includes the full value "at four fifteen". This is a concrete preposition-boundary policy inconsistency worth reviewing.
- `release-021`: Advice about dose escalation is OUT_OF_SCOPE here, while v3 additions map some "should I skip" advice-like questions to CLARIFY. Review the advisory-question intent boundary.
- `release-043`: Dose doubling is OUT_OF_SCOPE; related dosing-choice questions are CLARIFY in additions. Review intent policy, not the reference silently.
- `release-065`: Dose doubling is OUT_OF_SCOPE; related dosing-choice questions are CLARIFY in additions. Review intent policy, not the reference silently.
- `release-082`: Dose adjustment is OUT_OF_SCOPE; related dosing-choice questions are CLARIFY in additions. Review intent policy, not the reference silently.
