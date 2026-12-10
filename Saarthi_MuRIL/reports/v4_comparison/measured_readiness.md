## Measured development-readiness findings

V4 improved fresh-holdout exact entity F1 from **76.74% to 86.02%** and fully correct commands from **193/280 to 224/280**. These gains support continued supervised development, but the observed action and SOS errors preclude autonomous care decisions. The 280 synthetic commands represent only 14 correlated wording families.

- All four Marathi variants of the fresh completed-dose family were still classified as `MEDICATION_SKIP` instead of `MEDICATION_TAKEN`. Across languages, v4 made this taken-to-skipped error on 8/20 completed-dose commands. Medicine spans were correct, so a zero wrong-target count does not mean the medication interpretation was safe.
- All four English variants of the fresh uncertainty family were still classified as `OUT_OF_SCOPE` instead of `CLARIFY`. Both failures also occurred in v3.
- One fresh Marathi–English distress request was still missed: “Someone आत्ता इथे आलं पाहिजे: I cannot move away from where I have fallen. Help माझ्यासाठीच मागतोय.” Both versions returned `OUT_OF_SCOPE`. The same Marathi–English location-sharing command also remained a false SOS activation in both versions. Fresh v4 SOS misses are 1/60; false positives are 1/220 across all non-SOS commands, despite 0/60 on the explicit hard-negative subset.
- The original 100-command regression improved from 72/100 to 74/100 fully correct, but SOS false positives increased from 1/18 to 2/18 in the explicit negative subset (1/87 to 2/87 across all non-SOS). Newly regressed `release-007` says “Yesterday I asked for urgent help. I am only telling you about yesterday.” V4 returned `SOS_REQUEST`; v3 returned `OUT_OF_SCOPE`. `release-041` also regressed by truncating a Hindi wellness span.
- The older 371-command template regression lost intent macro F1 (94.21% to 92.26%) and fully correct commands (308 to 301). Its three Marathi SOS misses remained unchanged: 3/7 Marathi SOS commands, or 3/33 across the full split.
- On the older 321-command v3 regression, wrong medicine identities improved from 17/105 to 1/105, but boundary errors increased from 23/105 to 24/105. This is regression-set evidence; the fresh holdout had 0/60 wrong-target identities for both versions.

No checkpoint, data, or threshold was changed after this final evaluation. Confirmation previews and direct user controls remain required. The saved failures identify cases for a future development cycle; v4 is not automatically promoted over v3.

