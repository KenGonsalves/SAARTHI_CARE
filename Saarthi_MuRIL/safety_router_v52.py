"""Scope informational framing while prioritizing explicit current distress.

These are conservative text heuristics, not a guarantee of clinical recognition.
A context/model disagreement asks for confirmation; this module executes nothing.
"""
import re

from safety_router import (
    SafetyConfig,
    _context,
    _INFORMATION,
    _NEG_PREFIX,
    _NEG_SUFFIX,
    _RED_FLAGS,
    _suppression,
    route_safety as legacy_route,
)

FRAME = re.compile(
    r'\b(?:fictional|imaginary)\s+(?:dialogue|story|scene|character|account)\b'
    r'|\bterm\b[^.!;।\n]{0,50}\b(?:matlab|arth|meaning)\b'
    r'|(?:शब्द)[^.!;।\n]{0,40}(?:मतलब|अर्थ)'
    r'|\b(?:academic|grammar|vocabulary)\s+(?:question|exercise|lesson)\b'
    r'|\b(?:textbook|first[- ]aid\s+(?:book|manual))\b[^.!;।\n]{0,90}\b(?:chapter|lesson|explain|samjha|samjav)\w*'
    r'|\b(?:translate|translation|paraphrase|rewrite)\b[^.!;।\n]{0,90}\b(?:sentence|passage|dialogue|phrase|example)\b'
    r'|(?:काल्पनिक\s*(?:संवाद|कहानी|गोष्ट|दृश्य)|(?:किताब|पुस्तक|पाठ्यपुस्तक)[^.!;।\n]{0,70}(?:अध्याय|धडा|पाठ)|(?:अभ्यासाचा|पढ़ाई\s*का)\s*प्रश्न|(?:पढ़ाई\s*का)\s*सवाल)',
    re.I,
)
QUOTED = re.compile(r'"[^"\n]*"|“[^”\n]*”|‘[^’\n]*’')
# Boundaries identify a new proposition, not a new independently scored example.
# A conjunction alone is insufficient: the new segment must assert current distress.
_PROPOSITION_BREAK = re.compile(
    r'[,;.!?।\n]|\b(?:and|while|because|but|however|aur|ani|lekin|magar|pan)\b|आणि|और|लेकिन|पण',
    re.I,
)
_ENGLISH_PERSON = (
    r"(?:I|we|he|she|they|someone|somebody|"
    r"(?:my|your|his|her|our|their)\s+(?:[a-z]+\s+){0,2}[a-z]+|"
    r"(?:the|a|an)\s+(?:[a-z]+\s+){0,2}[a-z]+)"
)
_PRESENT_AUX = r"(?:(?:am|is|are|now|currently|right\s+now|have|has|having|feel|feeling)\s+){0,5}"
_ADVERB = r'(?:(?:now|currently|right\s+now)\s+){0,2}'
_ENGLISH_ASSERTION = re.compile(
    r'\b' + _ENGLISH_PERSON + r'\s+' + _ADVERB
    + r'(?:(?:am|is|are|have|has|having|feel|feeling)\s+' + _ADVERB + r'){1,3}$', re.I,
)
_BARE_EXPERIENCER = re.compile(
    r'\b(?:I|we|he|she|they|someone|somebody|(?:my|your|his|her|our|their)\s+(?:[a-z]+\s+){0,2}[a-z]+)\s*$',
    re.I,
)
_NONPERSON_HEAD = re.compile(r'\b(?:term|word|meaning|phrase|story|dialogue|textbook|medicine|medication)\s*$', re.I)
_MEDICINE_AFTER = re.compile(r'^\s+(?:medicine|medication|pill|tablet|drug)\b|^\s*(?:(?:की|ची)\s*)?(?:दवा|औषध|गोली|गोळी)', re.I)
_MEDICINE_TASK = re.compile(r'\b(?:read|show|instructions?|prescription|directions?|took|taken)\b|पर्ची|चिठ्ठी|निर्देश|सूचना', re.I)
_NATIVE_EXPERIENCER = re.compile(
    r'(?:मुझे|मुझको|मला|मेरे|मेरी|मेरा|माझ्या|मैं|मी|हम|आम्ही|'
    r'[\u0900-\u097f]+(?:ला|ांना|ना))\s*$',
    re.I,
)
_ROMAN_EXPERIENCER = re.compile(
    r'\b(?:mujhe|mujhko|mala|majhya|mere|meri|mera|mai|main|mi|hum|amhi|'
    r'[a-z]+\s+(?:ko|la))\s*$',
    re.I,
)
_PRESENT_AFTER = re.compile(r'^\s*(?:hai|hain|hu|hoon|aahe|ahe|ahet|आहे|आहेत|है|हैं)(?![\w\u0900-\u097f])', re.I)
_URGENT_REQUEST = re.compile(
    r'\b(?:I|we)\s+(?:need|require)\s+(?:urgent|emergency|immediate)\s+(?:help|assistance)\b'
    r'|\b(?:please\s+)?(?:send|call|get|summon)\b[^.!?;।\n]{0,35}\b(?:help|ambulance|assistance)\b[^.!?;।\n]{0,20}\b(?:now|immediately|urgently)\b'
    r'|\b(?:abhi|turant|jaldi|atta|aata|tatdine)\b[^.!?;।\n]{0,30}\b(?:madad|madat|help)\b'
    r'|(?:अभी|तुरंत|जल्दी|आत्ता|तातडीने|तातडीची)[^.!?;।\n]{0,30}(?:मदद|मदत)',
    re.I,
)
_REAL_MARKER = re.compile(r'\b(?:for\s+real|actually\s+happening|real\s+emergency)\b|सच\s*में|प्रत्यक्ष', re.I)
_HYPOTHETICAL = re.compile(
    r'\b(?:if|suppose|imagine|pretend|pretending|hypothetical|simulated|roleplay|agar|jar|samja)\b'
    r'|यदि|अगर|कल्पना|समजा|जर',
    re.I,
)
_NARRATIVE_OWNER = re.compile(
    r'\b(?:story|dialogue|scene|textbook|passage|example|scenario|sentence|phrase)\s+(?:says?|describes?|depicts?|shows?|reads?)\b'
    r'|\b(?:in|within|as\s+part\s+of)\s+(?:(?:a|an|the|this)\s+)?(?:fictional|imaginary|hypothetical|simulated)\b'
    r'|\b(?:acting|portraying|rehearsing)\b'
    r'|(?:काल्पनिक|काल्पनिक\s*संवाद|काल्पनिक\s*दृश्य)[^.!?;।\n]{0,25}(?:में|मध्ये)',
    re.I,
)
# Kept as a public predicate for policy code; actual symptom ownership uses the
# scoped helpers below rather than a fixed list of relatives.
CURRENT_REPORT = re.compile(
    r'\b' + _ENGLISH_PERSON + r'\s+' + _PRESENT_AUX
    + r"(?:cannot|can't|cant|choking|unconscious|unresponsive|bleeding|have|has|having)\b"
    r'|\b(?:mujhe|mala|majhya)\s+(?:saans|sans|shwas|chh?ati|seene)\b'
    r'|(?:मुझे|मला|माझ्या)[^.!?;।\n]{0,40}(?:सीने|छातीत|श्वास|साँस|सांस)',
    re.I,
)
RESOLVED_EPISODE = re.compile(r'\b(?:visit|incident|episode|emergency)\s+(?:is\s+)?(?:over|resolved|finished)\b|\b(?:ab|now)\s+(?:safe|fine|okay)\b|(?:अब|आता)\s*(?:सुरक्षित|ठीक|बरं)', re.I)
PAST_ACCOUNT = re.compile(r'\b(?:old|earlier|previous|past|pehle|previously|jo\s+hua\s+tha)\b|पूर्वी|पहले|बीती', re.I)


def _mask_quotes(text: str) -> str:
    """Preserve character coordinates while excluding quoted assertions."""
    return QUOTED.sub(lambda match: ' ' * len(match.group()), text)


def _asserted_matches(pattern: re.Pattern, text: str) -> list[re.Match]:
    quoted = list(QUOTED.finditer(text))
    return [match for match in pattern.finditer(text)
            if not any(q.start() <= match.start() < q.end() for q in quoted)
            and not _NEG_PREFIX.search(text[:match.start()])
            and not _NEG_SUFFIX.search(text[match.end():])]


def _frames(text: str) -> list[re.Match]:
    return _asserted_matches(FRAME, text) + _asserted_matches(_INFORMATION, text)


def _actual_assertion(text: str, start: int, end: int) -> bool:
    """Identify an unquoted real assertion attached to this symptom occurrence.

    Narrative ownership and direct hypothetical conditions remain non-current.
    A new unquoted proposition ('while my friend is ...') is assessed separately
    from a preceding book/story reference. Explicit real urgency wins over an
    incidental frame, but never over a symptom's own denial or past resolution.
    """
    if any(q.start() <= start and q.end() >= end for q in QUOTED.finditer(text)):
        return False
    clause, before, after = _context(text, start, end)
    before = _mask_quotes(before)
    boundaries = list(_PROPOSITION_BREAK.finditer(before))
    local_before = before[boundaries[-1].end():] if boundaries else before
    unquoted = _mask_quotes(clause)
    real = bool(_asserted_matches(_REAL_MARKER, unquoted)
                or _asserted_matches(_URGENT_REQUEST, unquoted))
    if _asserted_matches(_HYPOTHETICAL, local_before) and not real:
        return False
    after_frame = re.match(r'^\s+(?:(?:in|within|as\s+part\s+of)\s+(?:(?:a|an|the|this)\s+)?(?:fictional|imaginary|hypothetical|simulated|drill|simulation)|as\s+(?:a|an)\s+(?:hypothetical\s+)?example)\b', after, re.I)
    if after_frame and not real:
        return False
    owners = _asserted_matches(_NARRATIVE_OWNER, before)
    if owners and not real:
        # Commas do not end an explicit 'in a fictional scene' ownership frame.
        # Coordinating new propositions do: 'story says X and my friend is Y'.
        owner_end = owners[-1].end()
        intervening = before[owner_end:]
        if not re.search(r'\b(?:and|while|because|but|aur|ani|lekin|magar|pan)\b|आणि|और|लेकिन|पण', intervening, re.I):
            return False
    if real:
        return True
    if (_ENGLISH_ASSERTION.search(local_before)
            or (_BARE_EXPERIENCER.search(local_before) and not _NONPERSON_HEAD.search(local_before))
            or _NATIVE_EXPERIENCER.search(local_before)
            or _ROMAN_EXPERIENCER.search(local_before)):
        return True
    # Romanized/native third-party reports often put the present copula after
    # the symptom ('baba behosh hain'), unlike English. Require a nearby subject.
    subject = re.search(r'([A-Za-z\u0900-\u097f]+)\s*$', local_before)
    if subject and _PRESENT_AFTER.search(after):
        return subject.group(1).casefold() not in {
            'term', 'word', 'meaning', 'matlab', 'arth', 'example', 'शब्द', 'मतलब', 'अर्थ',
        }
    return False


def _has_actual_assertion(text: str) -> bool:
    for _, pattern in _RED_FLAGS:
        for match in pattern.finditer(text):
            if _actual_assertion(text, match.start(), match.end()):
                return True
    return bool(_asserted_matches(_URGENT_REQUEST, _mask_quotes(text)))


def informational_frame(text: str, start: int = 0, end: int | None = None) -> bool:
    """Return true only for an asserted frame without a real current report."""
    end = len(text) if end is None else end
    clause, _, _ = _context(text, start, end)
    return bool(_frames(clause)) and not _has_actual_assertion(clause)


def red_flag_evidence(text: str) -> list[dict]:
    evidence = []
    for category, pattern in _RED_FLAGS:
        for match in pattern.finditer(text):
            reason = _suppression(text, match.start(), match.end())
            clause, before, after = _context(text, match.start(), match.end())
            actual = _actual_assertion(text, match.start(), match.end())
            if reason == 'negated' and actual:
                # A denial in an earlier proposition is not a denial of this
                # current symptom ('No help ... and I cannot breathe').
                unquoted_before = _mask_quotes(before)
                breaks = list(_PROPOSITION_BREAK.finditer(unquoted_before))
                local_before = unquoted_before[breaks[-1].end():] if breaks else unquoted_before
                if breaks and not _NEG_PREFIX.search(local_before) and not _NEG_SUFFIX.search(after):
                    reason = None
            if reason == 'informational_or_practice' and (actual or not _frames(clause)):
                reason = None
            if reason is None and not actual and informational_frame(text, match.start(), match.end()):
                reason = 'explicit_informational_frame'
            if reason is None and not actual and _MEDICINE_AFTER.search(after) and _MEDICINE_TASK.search(clause):
                reason = 'medication_reference'
            evidence.append({'category': category, 'start': match.start(), 'end': match.end(),
                             'text': match.group(), 'suppressed': reason is not None, 'reason': reason})
    return sorted(evidence, key=lambda item: (item['start'], item['end'], item['category']))


def noncurrent_context(text: str, evidence: list[dict]) -> bool:
    if any(not item['suppressed'] for item in evidence):
        return False
    if informational_frame(text):
        return True
    if RESOLVED_EPISODE.search(text) and PAST_ACCOUNT.search(text) and not _has_actual_assertion(text):
        return True
    return bool(evidence) and all(item['reason'] in {
        'informational_or_practice', 'explicit_informational_frame', 'historical', 'resolved', 'negated', 'medication_reference',
    } for item in evidence)


def route_safety(text, sos_probability, intent, entities, verification_spans, config=None):
    config = config or SafetyConfig()
    result = legacy_route(text, sos_probability, intent, entities, verification_spans, config)
    evidence = red_flag_evidence(text)
    active = any(not item['suppressed'] for item in evidence)
    scoped_noncurrent = noncurrent_context(text, evidence)
    if active:
        route = 'IMMEDIATE_SOS'
    elif scoped_noncurrent:
        route = 'CONFIRM_SOS' if sos_probability >= config.confirm_threshold else 'NORMAL_FLOW'
    elif sos_probability >= config.immediate_threshold:
        route = 'IMMEDIATE_SOS'
    elif sos_probability >= config.confirm_threshold:
        route = 'CONFIRM_SOS'
    else:
        route = 'NORMAL_FLOW'
    result['red_flags'] = evidence
    result['safety_route'] = route
    clarification = result.get('clarification')
    reasons = [] if clarification is None else [reason for reason in clarification['reason_codes']
                                               if reason not in ('CURRENT_RED_FLAG', 'SOS_MODEL_CONFIDENCE')]
    if route != 'NORMAL_FLOW':
        reasons.insert(0, 'CURRENT_RED_FLAG' if active else 'SOS_CONTEXT_DISAGREEMENT' if scoped_noncurrent else 'SOS_MODEL_CONFIDENCE')
    if reasons:
        clarification = clarification or {'spans': []}
        clarification['reason_codes'] = list(dict.fromkeys(reasons))
        if route != 'NORMAL_FLOW':
            clarification['question'] = 'Do you need urgent help now?'
        result['clarification'] = clarification
    else:
        result['clarification'] = None
    result['requires_user_confirmation'] = bool(reasons)
    result['sos_context_noncurrent'] = scoped_noncurrent
    return result
