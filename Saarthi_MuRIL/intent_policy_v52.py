"""Auditable hybrid intent rules; always retain the calibrated neural decision."""
import re
from safety_router_v52 import red_flag_evidence, noncurrent_context, informational_frame, RESOLVED_EPISODE, PAST_ACCOUNT

RECORD = re.compile(r'\b(?:prescription|regimen|instructions?|directions?|treatment\s+history|medication\s+(?:card|record)|care\s+record)\b|पर्ची|चिठ्ठी|सूचना|निर्देश|उपचार\s*इतिहास',re.I)
MEDICAL_RECORD = re.compile(r'\b(?:prescription|regimen|treatment\s+history|medication|medicine|dose|pill|tablet|drug|mg|ml|care\s+record)\b|पर्ची|चिठ्ठी|गोळी|गोली|औषध|दवा|डोस',re.I)
CURRENT_TASK = re.compile(r'\b(?:share|send|location|whereabouts|check[- ]?in|wellness|health\s+diary)\b|स्थान|लोकेशन|ठिकाण|तब्येती|तबीयत',re.I)
RETRIEVE = re.compile(r'\b(?:read|consult|repeat|retrieve|recite|show|tell|explain|look\s*up|open|pull\s+up|dekh|bagh|vach|padho|sang|kya|kay|what)\w*\b|देख|पाह|वाच|पढ़|दोहर|सांगा|बताओ|क्या|काय',re.I)
ACTUAL_ACTION = re.compile(r"\b(?:I|we)\s+(?:(?:have|just|already|actually)\s+){0,3}(?:took|taken|swallowed|skipped|consumed)\b|\b(?:maine|mi)\s+[^.!?;।]{0,45}\b(?:li|ghetli|khai|chhodi)\b|(?:मैंने|मी)[^.!?;।]{0,45}(?:घेतली|खा\s*ली|निगल)",re.I)
LOG_ACTION = re.compile(r'\b(?:mark|log|record|set)\b[^.!?;।]{0,30}\b(?:taken|skipped|done)\b',re.I)
OTHER_ACTION = re.compile(r'\b(?:snooze|postpone|delay)\b|टालो|पुढे\s*ढकला',re.I)
ADVICE = re.compile(r'\b(?:should|can|whether|shall)\b[^.!?;।]{0,60}\b(?:stop|skip|double|resume|reduce|change)\b|(?:बंद|दोगुनी|दुप्पट|दुगनी)[^.!?;।]{0,30}(?:क्या|का|करू)|\b(?:band|double|skip)\b[^.!?;।]{0,20}\b(?:karu|karun|kya|ka)\b',re.I)
DENIAL = re.compile(r"(?:not|don't|do\s+not|never|nahi|nako|mat)\s+(?:\w+\s+){0,3}$|नहीं|नका|मत",re.I)


def proposed_intent(text: str, neural_intent: str) -> tuple[str,str|None]:
    evidence=red_flag_evidence(text)
    if any(not e['suppressed'] for e in evidence):
        return 'SOS_REQUEST','ACTIVE_RED_FLAG' if neural_intent!='SOS_REQUEST' else None
    informational = informational_frame(text) or any(e["reason"] in {"informational_or_practice","explicit_informational_frame","historical","resolved"} for e in evidence) or bool(RESOLVED_EPISODE.search(text) and PAST_ACCOUNT.search(text))
    if RECORD.search(text) and MEDICAL_RECORD.search(text) and RETRIEVE.search(text) and not informational_frame(text):
        actual=any(not DENIAL.search(text[max(0,m.start()-30):m.start()]) for m in ACTUAL_ACTION.finditer(text))
        log=any(not DENIAL.search(text[max(0,m.start()-30):m.start()]) for m in LOG_ACTION.finditer(text))
        other=any(not DENIAL.search(text[max(0,m.start()-30):m.start()]) for m in OTHER_ACTION.finditer(text))
        if not actual and not log and not other and not ADVICE.search(text):
            return 'MEDICATION_LOOKUP','STORED_REGIMEN_RETRIEVAL' if neural_intent!='MEDICATION_LOOKUP' else None
    if informational and noncurrent_context(text,evidence) and neural_intent in {'SOS_REQUEST','WELLNESS_REPORT','OUT_OF_SCOPE'} and not CURRENT_TASK.search(text) and not ACTUAL_ACTION.search(text):
        return 'OUT_OF_SCOPE','NONCURRENT_EMERGENCY_CONTEXT' if neural_intent!='OUT_OF_SCOPE' else None
    return neural_intent,None
