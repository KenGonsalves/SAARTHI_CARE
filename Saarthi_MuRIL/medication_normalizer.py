"""Offset-preserving medication qualifiers; never rewrite medicine identities.

These canonical strings are transcription metadata, not dosing recommendations.
Regex evidence without full learned span coverage has confidence=None. In
particular, an O-tag probability is never manufactured as action confidence.
"""
from __future__ import annotations

import math
import re
import unicodedata
from numbers import Real

VERIFICATION_LABELS = frozenset({"ACTION", "DOSAGE", "FREQUENCY"})


def _probability(value: object) -> bool:
    return (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(float(value)) and 0 <= value <= 1)


def validate_verification_spans(text: str, spans: list[dict]) -> None:
    """Reject malformed learned evidence rather than silently trusting it."""
    if not isinstance(text, str) or not isinstance(spans, list):
        raise ValueError("Text must be a string and verification_spans a list.")
    for span in spans:
        if not isinstance(span, dict) or span.get("label") not in VERIFICATION_LABELS:
            raise ValueError("Verification labels must be ACTION, DOSAGE or FREQUENCY.")
        start, end = span.get("start"), span.get("end")
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end <= len(text)
                or span.get("text") != text[start:end]):
            raise ValueError("Verification span offsets must exactly recover the source text.")
        if not _probability(span.get("confidence")):
            raise ValueError("Learned verification confidence must be finite and in [0,1].")


def _pattern(expression: str) -> re.Pattern:
    # ASCII word guards preserve Devanagari combining marks and allow native
    # suffix expressions to be written explicitly rather than using broken \b.
    return re.compile(r"(?<![A-Za-z0-9])(?:" + expression + r")(?![A-Za-z])", re.I)


_UNITS = r"m\s*g|m\s*l|milligrams?|millilit(?:er|re)s?|मिलीग्राम|मिलिग्राम|मि\.?\s*ग्रा\.?|मिलीलीटर|मिलिलीटर|मि\.?\s*ली\.?|tablets?|tabs?|goli(?:ya|yan)?|गोली|गोलियाँ|गोळी|गोळ्या"
_QUANTITY = re.compile(
    r"(?<![\w.])(?P<number>\d+(?:\.\d+)?|\.\d+|half|आधी|अर्धी)\s*"
    r"(?P<unit>" + _UNITS + r")(?![A-Za-z])", re.I,
)
_QUALIFIERS = (
    ("FREQUENCY", _pattern(r"o\.?d\.?|once\s+(?:a\s+day|daily)|एक\s+बार\s+रोज"), "once_daily"),
    ("FREQUENCY", _pattern(r"b\.?d\.?|b\.?i\.?d\.?|twice\s+(?:a\s+day|daily)"), "twice_daily"),
    ("FREQUENCY", _pattern(r"t\.?d\.?s\.?|t\.?i\.?d\.?|three\s+times\s+(?:a\s+day|daily)"), "three_times_daily"),
    ("FREQUENCY", _pattern(r"suba+h\s*sha+a?m|सुबह\s*शाम|सकाळ(?:ी)?\s*(?:आणि\s*)?संध्याकाळ(?:ी)?|sakali\s+sandhyakali"), "morning_evening"),
    ("FREQUENCY", _pattern(r"before\s+(?:food|meals?)|खाने\s+से\s+पहले|जेवणा(?:च्या\s*आधी|पूर्वी)|khane\s+(?:se\s+)?pehle|jevanachya\s+adhi"), "before_food"),
    ("FREQUENCY", _pattern(r"after\s+(?:food|meals?)|खाने\s+के\s+बाद|जेवणानंतर|khane\s+ke\s+baad|jevananantar"), "after_food"),
    ("DOSAGE", _pattern(r"half\s+(?:the\s+)?dose|आधी\s+(?:खुराक|डोस)|अर्धा\s+डोस|aadhi\s+(?:dose|khurak)"), "half_dose"),
    ("DOSAGE", _pattern(r"double\s+(?:the\s+)?dose|दोगुनी\s+खुराक|दुप्पट\s+डोस|dugna\s+dose|duppat\s+dose"), "double_dose"),
    ("ACTION", _pattern(r"stop|discontinue|band\s*(?:karo|karna)?|बंद\s*(?:करो|करा|करना)?|थांबवा"), "stop"),
    ("ACTION", _pattern(r"skip(?:ped)?|omit|छोड़(?:ना|ी|ा|ो)?|छोड(?:ना|ी|ा|ो)?|सोड(?:ली|ले|ा)|chho?d(?:i|a|na|o)|sod(?:li|le|a)"), "skip"),
    ("ACTION", _pattern(r"double|दोगुनी|दुप्पट|dugna|duppat"), "double"),
    ("ACTION", _pattern(r"resume|restart|फिर\s+शुरू|पुन्हा\s+सुरू|phir\s+shuru|punha\s+suru"), "resume"),
    ("ACTION", _pattern(r"take|taken|took|घेत(?:ली|ले|ला)|लिया|ली|liya|le\s+li|ghetli"), "take"),
    ("ACTION", _pattern(r"snooze|postpone|टालो|पुढे\s+ढकला"), "snooze"),
)


def _number(text: str) -> str:
    if text.lower() in {"half", "आधी", "अर्धी"}:
        return "0.5"
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)


def _unit(text: str) -> str:
    key = re.sub(r"[\s.]", "", text.lower())
    if key.startswith(("mg", "milligram", "मिलीग्राम", "मिलिग्राम", "मिग्रा")):
        return "mg"
    if key.startswith(("ml", "millil", "मिलीलीटर", "मिलिलीटर", "मिली")):
        return "ml"
    return "tablet"


def normalize_medication_details(text: str, verification_spans: list[dict]) -> list[dict]:
    """Return canonical qualifiers alongside exact original spans and evidence."""
    validate_verification_spans(text, verification_spans)
    lexical = []
    for match in _QUANTITY.finditer(text):
        lexical.append(("DOSAGE", match.start(), match.end(),
                        _number(match["number"]) + " " + _unit(match["unit"])))
    for match in _pattern(_UNITS).finditer(text):
        if not any(start <= match.start() and end >= match.end() for _, start, end, _ in lexical):
            lexical.append(("DOSAGE", match.start(), match.end(), _unit(match.group())))
    for label, pattern, normalized in _QUALIFIERS:
        lexical.extend((label, m.start(), m.end(), normalized) for m in pattern.finditer(text))
    details = []
    seen = set()
    for label, start, end, normalized in lexical:
        key = (label, start, end)
        if key in seen:
            continue
        seen.add(key)
        covering = [s for s in verification_spans if s["label"] == label
                    and s["start"] <= start and s["end"] >= end]
        details.append({"label": label, "start": start, "end": end,
                        "text": text[start:end], "normalized": normalized,
                        "confidence": min(float(s["confidence"]) for s in covering) if covering else None,
                        "evidence": "learned+deterministic" if covering else "deterministic"})
    for span in verification_spans:
        if any(d["label"] == span["label"] and d["start"] <= span["start"]
               and d["end"] >= span["end"] for d in details):
            continue
        details.append({"label": span["label"], "start": span["start"], "end": span["end"],
                        "text": span["text"], "normalized": None,
                        "confidence": float(span["confidence"]), "evidence": "learned"})
    return sorted(details, key=lambda d: (d["start"], d["end"], d["label"]))
