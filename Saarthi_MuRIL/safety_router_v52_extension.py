"""Candidate B: scoped Romanized distress coverage, added after candidate A.

The candidate-A pipeline and evidence remain immutable. This module only adds
explicit urgent requests / fall-related immobility. It changes no thresholds,
learned probabilities, weights, or external care state. A late SOS override
preserves the complete original proposal, including extracted drug identities.
"""
from __future__ import annotations

from copy import deepcopy
import re

from safety_router import _context, _suppression, _NEG_PREFIX
from safety_router_v52 import (
    QUOTED, _HYPOTHETICAL, _PROPOSITION_BREAK, _frames,
)

NEG = r'(?:nahi+n?|nahin|nhi|nai|na)'
PATTERNS = (
 ('romanized_fall_immobility', re.compile(
  r'\b(?:padlo|padli|padalo|padale|padle|gir\s+gaya|gir\s+gayi)\b[^.!?;।\n]{0,65}'
  r'(?:ubha\s+(?:rahu\s+)?shakat\s+'+NEG+r'|uth(?:u|ta)?\s+(?:yet\s+|shakat\s+)?'+NEG+r'|uth\s+'+NEG+r'\s*(?:pa|sak))\b', re.I)),
 ('explicit_urgent_request', re.compile(
  r'\b(?:mala|amha(?:la)?|mujhe|hame)\s+(?:real\s+)?(?:emergency\s+(?:response|help|madat|madad)|urgent\s+(?:help|madat|madad)|(?:tatdine|tatdichi|turant|abhi|lagech)\s+(?:madat|madad|help))\s+(?:hava|havi|have|pahije|chahiye)\b'
  r'|\b(?:koni\s+|konitari\s+)?(?:tatdine|lagech|turant|abhi)\s+(?:madatila|madat\s+karayla|madad\s+karne)\s+(?:ya|yaa|aao)\b'
  r'|\b(?:I|we)\s+(?:need|require)\s+(?:immediate|urgent|emergency)\s+(?:help|assistance|response)\b', re.I)),
)

_QUOTES = re.compile(QUOTED.pattern + r"|(?<!\w)'[^'\n]+'(?!\w)")
_TRANSLATION_TASK = re.compile(r'\b(?:translate|translation|rewrite|paraphrase|quote)\b', re.I)
_FOLLOWING_EXAMPLE = re.compile(
    r'^\s*,?\s*(?:as|in)\s+(?:a|an|the)\s+'
    r'(?:fictional|imaginary|hypothetical|simulated)\s+(?:example|scene|dialogue|scenario)\b', re.I,
)
_ROUTINE_OBJECT = (
    r'(?:app|login|password|homework|booking|appointment\s+booking|translation|'
    r'(?:medicine|medication|dose)\s+(?:reminder|schedule)|reminder\s+(?:setting|setup))'
)
_ROUTINE_HELP = re.compile(
    r'\b(?:with|for|using|regarding|about)\s+(?:(?:my|the|this|a)\s+)?' + _ROUTINE_OBJECT + r'\b'
    r'|\bto\s+(?:reset|fix|open|book|change|translate)\s+(?:(?:my|the|this|a)\s+)?' + _ROUTINE_OBJECT + r'\b',
    re.I,
)


def _mask_quoted(text: str) -> str:
    return _QUOTES.sub(lambda match: ' ' * len(match.group()), text)


def _scoped_reason(text: str, match: re.Match) -> tuple[str | None, str, str]:
    """Scope a complete request without treating its subject as missing.

    Conjunctions may introduce a new current request, but do not terminate an
    explicit if/imagine condition. Quotes are suppressing when presented as
    examples or translation tasks; a real person's quoted call stays eligible.
    """
    clause, before, after = _context(text, match.start(), match.end())
    masked_before = _mask_quoted(before)
    breaks = list(_PROPOSITION_BREAK.finditer(masked_before))
    start = breaks[-1].end() if breaks else 0
    local_before = before[start:]
    local = local_before + match.group() + after
    reason = _suppression(local, len(local_before), len(local_before) + len(match.group()))
    conditional = [m for m in _HYPOTHETICAL.finditer(masked_before)
                   if not _NEG_PREFIX.search(masked_before[:m.start()])]
    if conditional:
        return 'hypothetical_distress', before, after
    quoted = any(q.start() <= match.start() and q.end() >= match.end()
                 for q in _QUOTES.finditer(text))
    if quoted and (_frames(clause) or _TRANSLATION_TASK.search(_mask_quoted(clause))):
        return 'quoted_distress_example', before, after
    if re.match(r'^\s*(?:hota|hoti|hote|tha|thi|the|navhta|navhata)\b', after, re.I):
        return 'past_distress', before, after
    if _FOLLOWING_EXAMPLE.search(after):
        return 'explicit_informational_frame', before, after
    if _frames(local):
        reason = reason or 'explicit_informational_frame'
    return reason, before, after


def extension_evidence(text: str) -> list[dict]:
    """Return source-coordinate evidence; never execute or alter a care action."""
    result = []
    for category, pattern in PATTERNS:
        for match in pattern.finditer(text):
            reason, before, after = _scoped_reason(text, match)
            # Task objects must attach to the help request. A separate medical
            # red flag is handled independently and cannot be demoted here.
            trailing_task = re.split(r'\b(?:because|and|but)\b|[;.!?।]', after, maxsplit=1, flags=re.I)[0]
            leading_task = any(re.fullmatch(r'\s*,?\s*', before[item.end():])
                               for item in _ROUTINE_HELP.finditer(before))
            if category == 'explicit_urgent_request' and (
                    _ROUTINE_HELP.search(trailing_task)
                    or leading_task):
                reason = 'routine_help_context'
            result.append({'category':category,'start':match.start(),'end':match.end(),
                           'text':match.group(),'suppressed':reason is not None,'reason':reason})
    return sorted(result,key=lambda e:(e['start'],e['end'],e['category']))


def apply_extension(prediction: dict) -> dict:
    """Add auditable coverage without presenting rule output as neural success."""
    output = deepcopy(prediction)
    output['pipeline_candidate'] = '5.2-B'
    evidence = extension_evidence(output['text'])
    output['red_flags'] += evidence
    active = any(not item['suppressed'] for item in evidence)
    if not active:
        return output
    output['pre_safety_proposal'] = deepcopy(prediction)
    if output['intent'] != 'SOS_REQUEST':
        output['intent'] = 'SOS_REQUEST'
        output['intent_score'] = output['sos_probability']
        output['intent_policy_reason'] = 'CURRENT_DISTRESS_EXTENSION'
        output['entities'] = []
    output['intent_is_hybrid_proposal'] = True
    output['intent_score_source'] = 'calibrated_neural_probability_of_proposed_label'
    output['safety_route'] = 'IMMEDIATE_SOS'
    output['sos_context_noncurrent'] = False
    output['requires_user_confirmation'] = True
    clarification = output.get('clarification') or {'reason_codes':[], 'spans':[]}
    clarification['reason_codes'] = list(dict.fromkeys(['CURRENT_RED_FLAG',*clarification['reason_codes']]))
    clarification['question'] = 'Do you need urgent help now?'
    output['clarification'] = clarification
    output['development_next_step'] = 'show_immediate_sos_and_direct_control'
    return output
