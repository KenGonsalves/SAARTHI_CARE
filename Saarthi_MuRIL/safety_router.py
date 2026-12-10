"""Pure safety triage for a non-executing MuRIL interpretation proposal.

Rules are development heuristics, not a clinically validated emergency detector.
Context suppresses deterministic matches only; it never lowers a model score.
IMMEDIATE_SOS is a UI routing instruction, never an emergency-call side effect.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from numbers import Real

from medication_normalizer import normalize_medication_details


@dataclass(frozen=True)
class SafetyConfig:
    immediate_threshold: float = .85
    confirm_threshold: float = .35
    medication_token_threshold: float = .8

    def validate(self) -> None:
        for value in (self.immediate_threshold, self.confirm_threshold, self.medication_token_threshold):
            if not _probability(value):
                raise ValueError("Safety thresholds must be finite probabilities.")
        if not self.confirm_threshold < self.immediate_threshold:
            raise ValueError("SOS confirmation threshold must be below the immediate threshold.")


def _probability(value: object) -> bool:
    return (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(float(value)) and 0 <= value <= 1)


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.I)


# Pattern-specific transliteration variants avoid unrestricted fuzzy edits that
# can erase negation or confuse short drug names with symptoms. Native-script
# patterns do not use Python \b, which splits Devanagari combining marks.
_BREATH_ROMAN = r"(?:saa?ns|saans|sh[vw]aa?s)"
_NEG_ROMAN = r"(?:nahi+n?|nahin|nai|nhi|nahii|not)"
_RED_FLAGS = (
    ("breathing", _rx(
        r"\b(?:can\s*not|can['’]?t|cant|unable\s+to|not\s+able\s+to)\s+bre(?:a)?th(?:e|ing)?\b"
        r"|\b(?:trouble|difficulty|difficulties|problem|problems|struggling)\s+(?:with\s+|in\s+|to\s+)?breath(?:e|ing)\b"
        r"|\bshort(?:ness)?\s+of\s+breath\b"
        r"|(?:सांस|साँस|श्वास)\s*(?:(?:लेने|घेता|घेण्यास)\s*)?(?:नहीं\s*आ\s*रही|नही\s*आ\s*रही|नहीं\s*ले\s*पा|घेता\s*येत\s*नाही|येत\s*नाही|(?:घ्यायला|घेताना)\s*त्रास|त्रास|लेने\s*में\s*(?:दिक्कत|तकलीफ)|(?:में\s*)?(?:दिक्कत|तकलीफ)|घेता\s*येत\s*नव्हता)"
        r"|" + _BREATH_ROMAN + r"\s*(?:(?:lene\s*(?:me[iy]?n)?|gh?eta|ghenyas)\s*)?(?:"
        + _NEG_ROMAN + r"\s*(?:aa?\s*rah[ia]|aa?\s*raha|le\s*pa)|yet\s*" + _NEG_ROMAN
        + r"|(?:me[iy]?n\s*)?(?:dikkat|takli[fph]+)|ghya(?:y)?la\s+tra+a?s)"
    )),
    ("chest_pain", _rx(
        r"\b(?:severe\s+|crushing\s+|heavy\s+|sudden\s+)?chest\s*(?:pain|pressure|tightness)\b"
        r"|(?:सीने\s*(?:में\s*)?(?:दर्द|दबाव)|छाती(?:त|मध्ये)?\s*(?:दुखत|दुखणे|दर्द|दबाव|कळ))"
        r"|\b(?:seene|sine|chh?ati(?:t)?)\s*(?:me[iy]?n\s*)?(?:dard|dukh(?:ta|te|tay|t)|dukhat|dabav)\b"
    )),
    ("severe_bleeding", _rx(
        r"\b(?:severe|heavy|uncontrolled|profuse)\s+bleeding\b"
        r"|\bbleeding\s+(?:(?:will\s*not|won['’]?t|wont|does\s*not|doesn['’]?t)\s*stop|heavily)\b"
        r"|(?:खून\s*(?:बहना\s*)?(?:बंद\s*नहीं|रुक\s*नहीं)|रक्त\s*(?:थांबत\s*नाही|खूप\s*वाहत)|जास्त\s*रक्तस्त्राव)"
        r"|\b(?:khoon|khun)\s*(?:ruk\s*" + _NEG_ROMAN + r"|band\s*" + _NEG_ROMAN + r")"
        r"|\brakta\s+thambat\s+" + _NEG_ROMAN
    )),
    ("unresponsive", _rx(
        r"\bunconscious\b|\bunresponsive\b|\bnot\s+responding\b|\b(?:cannot|can['’]?t)\s+wake\s+(?:him|her|them|up)\b"
        r"|(?:बेहोश|बेशुद्ध)|\b(?:behosh|behos|beshuddh|beshudh)\b"
    )),
    ("choking", _rx(r"\bchoking\b|दम\s*घुट\s*रहा|घशात\s*अडकल|\bdam\s+ghut\s+raha\b")),
    ("stroke_signs", _rx(
        r"\b(?:face\s+(?:is\s+)?drooping|(?:sudden\s+)?(?:one[- ]sided|one\s+side)\s+(?:weakness|paralysis)|slurred\s+speech)\b"
        r"|(?:चेहर[ाे]\s*(?:एक\s*तरफ\s*)?(?:टेढ़ा|वाकडा)|बोलण[ेें]\s*अचानक\s*अडखळत|एक\s*बाजू\s*अचानक\s*कमजोर)"
        r"|\b(?:chehra\s+tedha|ek\s+baju\s+kamjor)\b"
    )),
    ("fall_immobile", _rx(
        r"\b(?:fell|fallen|fall)\b[^.!?;।\n]{0,55}\b(?:cannot|can['’]?t|unable\s+to|can\s*not)\s+(?:get\s+up|stand|move)\b"
        r"|(?:पडल[ोीा]|गिर\s*गया|गिर\s*गई)[^.!?;।\n]{0,45}(?:उठता\s*येत\s*नाही|उठ\s*नहीं\s*(?:पा|सक))"
        r"|\b(?:padlo|padli|gir\s+gaya|gir\s+gayi)\b[^.!?;।\n]{0,45}(?:uthta\s+yet\s*" + _NEG_ROMAN + r"|uth\s*" + _NEG_ROMAN + r"\s*(?:pa|sak))"
    )),
)

_CLAUSE_BREAK = _rx(r"[.!?;।\n]|\b(?:but|however|lekin|magar|pan|par)\b|लेकिन|मगर|परंतु|पण|(?<!\S)पर(?!\S)")
_INFORMATION = _rx(
    # An asserted informational frame is evidence; merely mentioning a video,
    # practice session or article while reporting real distress is not.
    r"\b(?:what\s+should\s+I\s+do\s+if|how\s+to\s+(?:recognize|identify)|definition\s+of|meaning\s+of)\b"
    r"|\bexplain\s+(?:the|this)\s+term\b"
    r"|\bwhat\s+(?:does|is)\b[^.!?;।\n]{0,80}\b(?:mean|meaning|definition)\b"
    r"|\bexplain\s+what\b[^.!?;।\n]{0,80}\bmeans?\b"
    r"|\b(?:leaflet|article|video|textbook)\s+(?:says?|describes?|explains?|defines?|lists?)\b"
    r"|\b(?:fictional|imaginary)\s+(?:scene|story)\s+(?:describes?|shows?|says?)\b"
    r"|\b(?:as\s+an?\s+example|is\s+an?\s+example|hypothetical\s+(?:example|case|scenario))\b"
    r"|\b(?:this|it)\s+is\s+(?:(?:only|just)\s+)?(?:a\s+)?(?:practice\s+)?(?:drill|simulation|rehearsal)\b"
    r"|\bin\s+(?:this|a|the)\s+(?:practice\s+)?(?:drill|simulation|rehearsal)\b"
    r"|\b(?:practice|simulated|hypothetical)\s+patient\b"
    r"|(?:यह|हे|हा)\s*(?:(?:सिर्फ|केवल|फक्त)\s*)?(?:अभ्यास|सराव|उदाहरण|प्रशिक्षण)"
    r"|(?:के\s+बारे\s+में|बद्दल)\s*(?:जानकारी|माहिती|मतलब|अर्थ)"
    r"|\b(?:yeh|yah|he|ha)\s+(?:(?:sirf|fakt|fakta)\s+)?(?:abhyas|sarav|practice|simulation)\b"
    r"|\b(?:ke\s+baare\s+mein|baddal)\s+(?:jaankari|jankari|mahiti|matlab)\b"
)
_HISTORICAL = _rx(
    r"\b(?:yesterday|last\s+(?:night|week|month|year)|earlier\s+today|previously|used\s+to|in\s+the\s+past)\b"
    r"|(?:काल[^.!?;।\n]{0,45}(?:होत|नव्हत)|कल[^.!?;।\n]{0,45}(?:था|थी|थे))"
    r"|\bkal\b[^.!?;।\n]{0,45}\b(?:tha|thi|the|hota|hoti|navhta|navhata)\b"
)
_CURRENT = _rx(r"\b(?:now|currently|right\s+now|ab|abhi|aata|atta|again|phir\s+se|punha)\b|अभी|आत्ता|सध्या|फिर\s*से|पुन्हा")
_RESOLVED = _rx(
    r"\b(?:I\s+am\s+(?:fine|okay|ok|well)\s+now|(?:fine|okay|ok|well)\s+now|resolved|has\s+stopped|is\s+gone)\b"
    r"|\b(?:thee?k\s+(?:hai\s+ab|hoon\s+ab|hun\s+ab)|ab\s+(?:sab\s+)?thee?k|aata\s+bar[ae]\s+(?:aahe|ahe))\b"
    r"|(?:अब\s*(?:ठीक|बेहतर)|अब\s*सब\s*ठीक|आता\s*बर[ेा]\s*आहे|आता\s*ठीक\s*आहे)"
)
_NEG_PREFIX = _rx(
    r"(?:\bno\b|\bnot\b|\bwithout\b|\bdeny\b|\bdenies\b|\bnever\b|"
    + r"\b" + _NEG_ROMAN + r"\b|नहीं|नही|नाही)"
    r"(?:\s+[^\s,:.!?;।]+){0,4}\s*$"
)
_NEG_SUFFIX = _rx(
    r"^\s*(?:(?:is|are|hai|aahe|ahe|है|आहे)\s*)?(?:"
    + _NEG_ROMAN + r"\b|नहीं|नही|नाही)(?:\s|[,.!?;।]|$)"
)
_MEDICATION_CONTEXT = _rx(
    r"\b(?:medicine|medication|pill|tablet|dose|dosage|goli|dawa|aushadh)\b"
    r"|(?:दवा|दवाई|गोली|गोळी|गोळ्या|औषध|डोस|खुराक)"
)
_MEDICATION_INTENTS = frozenset({"MEDICATION_TAKEN", "MEDICATION_SKIP", "MEDICATION_SNOOZE", "MEDICATION_LOOKUP"})
_BASE_CONFIRMATION = {
    "MEDICATION_TAKEN": "CONFIRM_ACTIVE_DOSE",
    "MEDICATION_SKIP": "CONFIRM_ACTIVE_DOSE",
    "MEDICATION_SNOOZE": "CONFIRM_ACTIVE_DOSE",
    "SOS_REQUEST": "CONFIRM_SOS_REQUEST",
    "LOCATION_SHARE": "CONFIRM_LOCATION_CONSENT",
    "WELLNESS_REPORT": "CONFIRM_WELLNESS_ENTRY",
}


def _context(text: str, start: int, end: int) -> tuple[str, str, str]:
    left, right = 0, len(text)
    for boundary in _CLAUSE_BREAK.finditer(text):
        if boundary.end() <= start:
            left = boundary.end()
        elif boundary.start() >= end:
            right = boundary.start()
            break
    return text[left:right], text[left:start], text[end:right]


def _suppression(text: str, start: int, end: int) -> str | None:
    clause, before, after = _context(text, start, end)
    # Negation outside the symptom match is distinct from intrinsic inability
    # inside it (cannot breathe, bleeding won't stop, saans nahi aa rahi).
    if _NEG_PREFIX.search(before) or _NEG_SUFFIX.search(after):
        return "negated"
    for information in _INFORMATION.finditer(clause):
        if not _NEG_PREFIX.search(clause[:information.start()]):
            return "informational_or_practice"
    for resolved in _RESOLVED.finditer(clause):
        # A later explicit resolution can close this symptom mention. An earlier
        # resolution does not negate newly stated distress; "not fine now" is
        # not a resolution at all.
        if resolved.start() >= len(before) + end - start and not _NEG_PREFIX.search(clause[:resolved.start()]):
            return "resolved"
    historical = _HISTORICAL.search(clause)
    if historical and not _CURRENT.search(before[historical.end():] if historical.end() <= len(before) else after):
        return "historical"
    return None


def red_flag_evidence(text: str) -> list[dict]:
    """Return matched symptoms and auditable suppression without text rewriting."""
    evidence = []
    for category, pattern in _RED_FLAGS:
        for match in pattern.finditer(text):
            reason = _suppression(text, match.start(), match.end())
            evidence.append({"category": category, "start": match.start(), "end": match.end(),
                             "text": match.group(), "suppressed": reason is not None,
                             "reason": reason})
    return sorted(evidence, key=lambda item: (item["start"], item["end"], item["category"]))


def route_safety(text: str, sos_probability: float, intent: str, entities: list[dict],
                 verification_spans: list[dict], config: SafetyConfig | None = None) -> dict:
    """Return routing metadata only; no mutations, network calls or care actions."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Safety routing requires a non-empty transcript.")
    if not _probability(sos_probability):
        raise ValueError("SOS probability must be finite and in [0,1].")
    config = config or SafetyConfig()
    if not isinstance(config, SafetyConfig):
        raise ValueError("config must be a SafetyConfig instance.")
    config.validate()
    if not isinstance(intent, str) or not isinstance(entities, list):
        raise ValueError("Intent must be a string and entities a list.")
    if any(not isinstance(entity, dict) for entity in entities):
        raise ValueError("Each entity must be a dictionary.")
    details = normalize_medication_details(text, verification_spans)
    red_flags = red_flag_evidence(text)
    active_red_flag = any(not item["suppressed"] for item in red_flags)
    if sos_probability >= config.immediate_threshold or active_red_flag:
        safety_route = "IMMEDIATE_SOS"
    elif sos_probability >= config.confirm_threshold:
        safety_route = "CONFIRM_SOS"
    else:
        safety_route = "NORMAL_FLOW"
    reasons = []
    if safety_route != "NORMAL_FLOW":
        reasons.append("CURRENT_RED_FLAG" if active_red_flag else "SOS_MODEL_CONFIDENCE")
    if intent in _BASE_CONFIRMATION:
        reasons.append(_BASE_CONFIRMATION[intent])
    medication_context = (intent in _MEDICATION_INTENTS or bool(verification_spans)
                          or any(e.get("label") == "MEDICINE" for e in entities)
                          or _MEDICATION_CONTEXT.search(text) is not None)
    clarification_spans = []
    if medication_context:
        high_risk = [d for d in details if d["normalized"] in {"stop", "skip", "double", "double_dose"}]
        low = [s for s in verification_spans if s["confidence"] < config.medication_token_threshold]
        uncovered = [d for d in details if d["confidence"] is None]
        if high_risk:
            reasons.append("HIGH_RISK_MEDICATION_ACTION")
        if low:
            reasons.append("LOW_MEDICATION_TOKEN_CONFIDENCE")
        if uncovered:
            reasons.append("UNVERIFIED_MEDICATION_QUALIFIER")
        seen = set()
        for span in high_risk + low + uncovered:
            key = (span["label"], span["start"], span["end"])
            if key not in seen:
                seen.add(key)
                clarification_spans.append(dict(span))
    clarification = None
    if reasons:
        if safety_route != "NORMAL_FLOW":
            question = "Do you need urgent help now?"
        elif medication_context:
            question = "Confirm the medication, action, dose and timing before any update."
        elif intent == "LOCATION_SHARE":
            question = "Confirm the recipient and consent to share your location."
        else:
            question = "Confirm these details before saving the update."
        clarification = {"reason_codes": list(dict.fromkeys(reasons)),
                         "question": question, "spans": clarification_spans}
    return {"safety_route": safety_route, "sos_probability": float(sos_probability),
            "requires_user_confirmation": bool(reasons), "clarification": clarification,
            "red_flags": red_flags}
