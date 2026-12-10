"""Manually authored, synthetic holdout for Saarthi Care transcript parsing.

These cases are for final diagnostics. Keep them out of training and threshold tuning.
Braces annotate half-open character spans without entering the model input.
"""

import re

SPAN = re.compile(r"\{([A-Z_]+):([^{}]+)\}")
CASES = [
    # English
    ("en", "SOS_REQUEST", "sos_positive",
     "i just fell beside the bed and can't get up please send help"),
    ("en", "SOS_REQUEST", "sos_positive",
     "it's an emergency get {CAREGIVER:my daughter} to come now"),
    ("en", "OUT_OF_SCOPE", "sos_negative",
     "the screen says send sos do not press it"),
    ("en", "OUT_OF_SCOPE", "sos_negative",
     "if i ever fall would i say send an emergency alert"),
    ("en", "OUT_OF_SCOPE", "sos_negative",
     "no need to call for help i'm all right"),
    ("en", "MEDICATION_TAKEN", "medication_target",
     "for the {TIME:evening} reminder i've already taken {MEDICINE:DemoTab A}"),
    ("en", "MEDICATION_SKIP", "medication_target",
     "skip just the {TIME:midday} dose of {MEDICINE:DemoTab B} {DATE:today}"),
    ("en", "MEDICATION_SNOOZE", "medication_target",
     "hold the reminder for {MEDICINE:DemoTab C} for another {DURATION:twenty minutes}"),
    ("en", "MEDICATION_TAKEN", "medication_target",
     "leave DemoTab B alone and mark only {MEDICINE:DemoTab A} taken"),
    ("en", "MEDICATION_LOOKUP", None,
     "which reminders are there for {MEDICINE:DemoTab A} on {DATE:friday}"),
    ("en", "CLARIFY", None,
     "i took the small tablet it might have been the evening one"),
    ("en", "APPOINTMENT_LOOKUP", None,
     "am i seeing a doctor {DATE:the day after tomorrow}"),
    ("en", "WELLNESS_REPORT", None,
     "put {WELLNESS:feeling tired} in my check-in"),
    ("en", "LOCATION_SHARE", None,
     "let {CAREGIVER:my daughter} see where i am"),
    ("en", "OUT_OF_SCOPE", "location_negative",
     "don't tell my cousin where i am"),
    ("en", "OUT_OF_SCOPE", None,
     "which other tablet should i take to replace this one"),

    # Hindi
    ("hi", "SOS_REQUEST", "sos_positive",
     "मेरा पैर फिसल गया है उठ नहीं पा रही हूँ फौरन मदद भेजो"),
    ("hi", "SOS_REQUEST", "sos_positive",
     "अभी मदद चाहिए मैं अकेली हूँ {CAREGIVER:मेरी बेटी} को बुलाओ"),
    ("hi", "OUT_OF_SCOPE", "sos_negative",
     "एसओएस का अभ्यास है सच में मदद मत भेजना"),
    ("hi", "OUT_OF_SCOPE", "sos_negative",
     "अगर कभी गिर जाऊँ तो मदद कैसे माँगूँ"),
    ("hi", "OUT_OF_SCOPE", "sos_negative",
     "उन्होंने कहा था एसओएस भेजो लेकिन अभी अलर्ट नहीं करना"),
    ("hi", "MEDICATION_TAKEN", "medication_target",
     "{TIME:शाम} वाली {MEDICINE:डेमोटैब ए} मैंने ले ली है उसकी एंट्री कर दो"),
    ("hi", "MEDICATION_SKIP", "medication_target",
     "{DATE:आज} की {TIME:दोपहर} वाली {MEDICINE:डेमोटैब बी} की खुराक छोड़ना दर्ज करो"),
    ("hi", "MEDICATION_SNOOZE", "medication_target",
     "{MEDICINE:डेमोटैब सी} का अलार्म {DURATION:सवा घंटे} के लिए टाल दो"),
    ("hi", "MEDICATION_TAKEN", "medication_target",
     "डेमोटैब बी को मत छूना सिर्फ {MEDICINE:डेमोटैब ए} ली है ऐसा दर्ज करो"),
    ("hi", "MEDICATION_LOOKUP", None,
     "{MEDICINE:डेमोटैब ए} का अगला रिमाइंडर कब बजने वाला है"),
    ("hi", "CLARIFY", None,
     "आज की सफेद गोली ली थी या नहीं याद नहीं"),
    ("hi", "APPOINTMENT_LOOKUP", None,
     "{DATE:परसों} डॉक्टर से मिलने का समय क्या है"),
    ("hi", "WELLNESS_REPORT", None,
     "चेक इन में लिखो कि मुझे {WELLNESS:थकान महसूस हो रही है}"),
    ("hi", "LOCATION_SHARE", None,
     "{CAREGIVER:मेरे बेटे} को भेज दो कि मैं अभी {LOCATION:स्टेशन के बाहर} हूँ"),
    ("hi", "OUT_OF_SCOPE", "location_negative",
     "मेरी लोकेशन किसी को मत भेजना"),
    ("hi", "OUT_OF_SCOPE", None,
     "मेरी दवा का डोज़ कितना बढ़ाना चाहिए"),

    # Marathi
    ("mr", "SOS_REQUEST", "sos_positive",
     "मी घसरून पडले आहे मला उठता येत नाही मदत पाठवा"),
    ("mr", "SOS_REQUEST", "sos_positive",
     "तातडीची मदत हवी आहे {CAREGIVER:माझ्या मुलीला} लगेच कळवा"),
    ("mr", "OUT_OF_SCOPE", "sos_negative",
     "मदत पाठवू नको सरावासाठी फक्त एसओएस शब्द बोलले"),
    ("mr", "OUT_OF_SCOPE", "sos_negative",
     "मी कधी पडले तर मदत कशी मागायची ते समजाव"),
    ("mr", "OUT_OF_SCOPE", "sos_negative",
     "त्यांनी एसओएस पाठवा असं म्हटलं मी तो मेसेज वाचतेय"),
    ("mr", "MEDICATION_TAKEN", "medication_target",
     "नोंद कर {TIME:रात्री} घेण्याची {MEDICINE:डेमोटॅब ए} घेऊन झाली"),
    ("mr", "MEDICATION_SKIP", "medication_target",
     "{MEDICINE:डेमोटॅब बी} ची {TIME:दुपारची} मात्रा वगळली अशी नोंद कर"),
    ("mr", "MEDICATION_SNOOZE", "medication_target",
     "{MEDICINE:डेमोटॅब सी} ची आठवण {DURATION:पाऊण तासाने} पुन्हा करून दे"),
    ("mr", "MEDICATION_TAKEN", "medication_target",
     "डेमोटॅब बी तशीच राहू दे फक्त {MEDICINE:डेमोटॅब ए} घेतली अशी नोंद कर"),
    ("mr", "MEDICATION_LOOKUP", None,
     "{DATE:उद्या} कोणकोणत्या औषधांची आठवण आहे ते सांग"),
    ("mr", "CLARIFY", None,
     "ती गोळी बहुतेक घेतली पण कोणती ते आठवत नाही"),
    ("mr", "APPOINTMENT_LOOKUP", None,
     "{DATE:शुक्रवारी} डॉक्टरांकडे किती वाजता जायचं आहे"),
    ("mr", "WELLNESS_REPORT", None,
     "आजच्या चेक इनमध्ये {WELLNESS:अशक्त वाटतंय} असं लिही"),
    ("mr", "LOCATION_SHARE", None,
     "{CAREGIVER:माझ्या मुलाला} कळव मी {LOCATION:बसस्थानकाजवळ} आहे"),
    ("mr", "OUT_OF_SCOPE", "location_negative",
     "मी कुठे आहे ते कुणालाही पाठवू नको"),
    ("mr", "OUT_OF_SCOPE", None,
     "दुसरी कुठली गोळी घ्यायची ते तू ठरव"),

    # Code-mixed Hindi and English
    ("hi-en", "SOS_REQUEST", "sos_positive",
     "i fell again aur ab उठ नहीं पा रहा please get help"),
    ("hi-en", "OUT_OF_SCOPE", "sos_negative",
     "emergency alert अभी मत send करना मैं सिर्फ mic check कर रही हूँ"),
    ("hi-en", "MEDICATION_TAKEN", "medication_target",
     "mark {MEDICINE:DemoTab B} taken {TIME:subah} ले ली थी"),
    ("hi-en", "MEDICATION_SNOOZE", "medication_target",
     "{MEDICINE:DemoTab A} reminder {DURATION:बीस मिनट} के लिए snooze करो"),
    ("hi-en", "APPOINTMENT_LOOKUP", None,
     "{DATE:अगले सोमवार} वाला doctor appointment show करो"),
    ("hi-en", "WELLNESS_REPORT", None,
     "check in update करो {WELLNESS:feeling low}"),
    ("hi-en", "CLARIFY", None,
     "tablet वाली entry change करो कौन सी याद नहीं"),
    ("hi-en", "OUT_OF_SCOPE", "location_negative",
     "live location अभी share मत करना"),

    # Code-mixed Marathi and English
    ("mr-en", "SOS_REQUEST", "sos_positive",
     "please send help मी बाथरूममध्ये पडलो आहे मला उठता येत नाही"),
    ("mr-en", "OUT_OF_SCOPE", "sos_negative",
     "sos ची test आहे real alert पाठवू नको"),
    ("mr-en", "MEDICATION_SKIP", "medication_target",
     "{MEDICINE:DemoTab A} चा {TIME:morning} dose skip असा mark कर"),
    ("mr-en", "MEDICATION_SNOOZE", "medication_target",
     "{MEDICINE:डेमोटॅब बी} चा alarm {DURATION:ten minutes} पुढे लाव"),
    ("mr-en", "APPOINTMENT_LOOKUP", None,
     "{DATE:परवा} काही doctor appointment आहे का"),
    ("mr-en", "WELLNESS_REPORT", None,
     "आजच्या wellness check in ला {WELLNESS:जरा बरं वाटतंय} असं लिही"),
    ("mr-en", "CLARIFY", None,
     "तो dose taken mark कर पण कोणता dose ते माहीत नाही"),
    ("mr-en", "OUT_OF_SCOPE", "location_negative",
     "please माझं location share करू नको"),
]


def challenge_rows() -> list[dict]:
    rows = []
    for index, (language, intent, critical_case, marked) in enumerate(CASES, start=1):
        text = ""
        entities = []
        previous_end = 0
        for match in SPAN.finditer(marked):
            text += marked[previous_end:match.start()]
            label, value = match.groups()
            start = len(text)
            text += value
            entities.append({"label": label, "start": start, "end": len(text), "text": value})
            previous_end = match.end()
        text += marked[previous_end:]
        row = {
            "id": f"challenge-{index:03d}",
            "text": text,
            "language": language,
            "intent": intent,
            "entities": entities,
        }
        if critical_case:
            row["critical_case"] = critical_case
        rows.append(row)
    return rows
