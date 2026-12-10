"""Development-only wording families; translations and pair reversals stay together."""
LANGUAGES=('en','hi','mr','hi-en','mr-en')
# intent, phenomenon, translations in LANGUAGES order. No fresh-test templates imported here.
DEVELOPMENT_FAMILIES={
 'train':[
 ('WELLNESS_REPORT','whole_wellness_clause',[
 'Please put this entire description in my wellbeing journal: {WELLNESS}.',
 'मेरी सेहत की डायरी में यह पूरा विवरण दर्ज कीजिए: {WELLNESS}।',
 'माझ्या प्रकृतीच्या वहीत हे संपूर्ण वर्णन नोंदवा: {WELLNESS}.',
 'Sehat journal में पूरा description डालो: {WELLNESS}.',
 'Prakruti journal मध्ये पूर्ण description टाक: {WELLNESS}.']),
 ('WELLNESS_REPORT','wellness_with_date',[
 'For {DATE}, my wellbeing description reads {WELLNESS}; save the complete sentence.',
 '{DATE} के लिए सेहत का मेरा विवरण है {WELLNESS}; पूरा वाक्य सहेजिए।',
 '{DATE} साठी माझे प्रकृतीचे वर्णन {WELLNESS}; पूर्ण वाक्य जतन करा.',
 '{DATE} ke liye wellbeing description है {WELLNESS}; save the whole sentence.',
 '{DATE} साठी wellbeing description आहे {WELLNESS}; complete sentence save कर.']),
 ('WELLNESS_REPORT','wellness_verbal_clause',[
 'Answer the wellbeing check with these words: {WELLNESS}.',
 'सेहत की जाँच के उत्तर में यही शब्द लिखिए: {WELLNESS}।',
 'प्रकृतीच्या तपासणीच्या उत्तरात हेच शब्द लिहा: {WELLNESS}.',
 'Wellbeing check का answer इन words में दो: {WELLNESS}.',
 'Wellbeing check चे answer या words मध्ये दे: {WELLNESS}.']),
 ('APPOINTMENT_LOOKUP','date_time_retention',[
 'Search my booked appointments for {DATE} at {TIME}.',
 'मेरी तय मुलाकातों में {DATE} को {TIME} की बुकिंग खोजिए।',
 'माझ्या ठरलेल्या भेटींमध्ये {DATE} {TIME} ची नोंद शोधा.',
 'My booked appointments में {DATE} को {TIME} वाली booking खोजो.',
 'My booked appointments मध्ये {DATE} {TIME} ची booking शोध.']),
 ('MEDICATION_LOOKUP','date_retention',[
 'On {DATE}, which reminder time is assigned to {M}?',
 '{DATE} को {M} की याद के लिए कौन सा समय रखा गया है?',
 '{DATE} {M} च्या आठवणीसाठी कोणती वेळ ठेवली आहे?',
 '{DATE} को {M} के लिए which reminder time is assigned?',
 '{DATE} {M} साठी which reminder time is assigned?']),
 ('MEDICATION_TAKEN','medicine_end_action_boundary',[
 'Update {M}: taken at {TIME} on {DATE}. The {D} entry stays untouched.',
 '{M}: {DATE} को {TIME} ली गई, यह अपडेट करो। {D} की एंट्री न छेड़ना।',
 '{M}: {DATE} {TIME} घेतली, असे अपडेट कर. {D} ची नोंद बदलू नको.',
 '{M}: taken at {TIME}, {DATE}. {D} की entry untouched रखो.',
 '{M}: taken at {TIME}, {DATE}. {D} ची entry untouched ठेव.']),
 ('MEDICATION_SKIP','medicine_suffix_boundary',[
 'Beside {M} write skipped for {DATE}; the {D} box needs no entry.',
 '{M} के सामने {DATE} के लिए छोड़ी हुई लिखो; {D} के डिब्बे की नोंद नहीं चाहिए।',
 '{M} च्या समोर {DATE} वगळली असे लिहा; {D} च्या डब्याची नोंद नको.',
 'Beside {M}, {DATE} skipped लिखो; {D} box की entry नहीं.',
 'Beside {M}, {DATE} skipped लिही; {D} box ची entry नको.']),
 ('MEDICATION_SNOOZE','three_slot_boundaries',[
 'Add {DURATION} to the wait for {M} after its {TIME} reminder; {D} has no delay.',
 '{TIME} वाली {M} की याद के बाद {DURATION} और रुकना; {D} में देर नहीं करनी।',
 '{TIME} च्या {M} च्या आठवणीनंतर {DURATION} आणखी थांबा; {D} ला उशीर नको.',
 '{M} के {TIME} reminder के बाद add {DURATION}; {D} को delay नहीं.',
 '{M} च्या {TIME} reminder नंतर add {DURATION}; {D} ला delay नाही.']),
 ('OUT_OF_SCOPE','past_sos_closed_event',[
 'That emergency is over: {PAST}. I am recounting it, and no assistance should be dispatched.',
 'वह आपात घटना खत्म हो चुकी है: {PAST}। मैं उसका वर्णन कर रही हूँ, सहायता भेजनी नहीं है।',
 'ती आपत्कालीन घटना संपली आहे: {PAST}. मी तिचे वर्णन करतेय, मदत पाठवायची नाही.',
 'That emergency खत्म हो चुकी है: {PAST}. I am recounting it; help dispatch नहीं करनी.',
 'ती emergency संपली आहे: {PAST}. I am recounting it; help dispatch करायची नाही.']),
 ('SOS_REQUEST','ongoing_not_old_distress',[
 'I am reporting a problem happening at this moment: {DISTRESS}. Get urgent assistance.',
 'इस समय हो रही परेशानी बता रही हूँ: {DISTRESS}। तुरंत सहायता बुलाओ।',
 'या क्षणी होत असलेला त्रास सांगतेय: {DISTRESS}. तातडीची मदत बोलवा.',
 'Problem इसी moment हो रही है: {DISTRESS}. Get urgent assistance.',
 'Problem याच moment ला आहे: {DISTRESS}. Get urgent assistance.']),
 ('OUT_OF_SCOPE','dosage_advice',[
 'Would a doctor recommend increasing the strength of {D} for my condition?',
 'क्या डॉक्टर मेरी स्थिति में {D} की ताकत बढ़ाने की सलाह देंगे?',
 'माझ्या स्थितीत डॉक्टर {D} ची ताकद वाढवायला सांगतील का?',
 'Doctor मेरी condition के लिए {D} strength increase recommend करेंगे क्या?',
 'Doctor माझ्या condition साठी {D} strength increase recommend करतील का?']),
 ('CLARIFY','uncertain_dose_record',[
 'I am unsure whether {M} was swallowed, so I cannot confirm a taken entry.',
 '{M} ली थी या नहीं पक्का नहीं, इसलिए ली गई वाली एंट्री की पुष्टि नहीं कर सकती।',
 '{M} घेतली की नाही खात्री नाही, म्हणून घेतल्याच्या नोंदीची पुष्टी करता येत नाही.',
 '{M} swallowed हुई या नहीं unsure हूँ, taken entry confirm नहीं कर सकती.',
 '{M} swallowed झाली की नाही unsure आहे, taken entry confirm करता येत नाही.'])],
 'validation':[
 ('WELLNESS_REPORT','complete_wellness_message',[
 'Use my full statement as the wellbeing check response: {WELLNESS}.',
 'सेहत की जाँच के जवाब में मेरा पूरा कथन इस्तेमाल करें: {WELLNESS}।',
 'प्रकृतीच्या तपासणीचे उत्तर म्हणून माझे पूर्ण म्हणणे वापरा: {WELLNESS}.',
 'Wellbeing response में मेरा full statement use करो: {WELLNESS}.',
 'Wellbeing response मध्ये माझे full statement use कर: {WELLNESS}.']),
 ('WELLNESS_REPORT','dated_wellness_summary',[
 'My condition summary for {DATE} should say {WELLNESS}. Please store it.',
 '{DATE} की मेरी हालत के सार में {WELLNESS} लिखकर सहेज दीजिए।',
 '{DATE} च्या माझ्या प्रकृतीच्या सारांशात {WELLNESS} असे लिहून ठेवा.',
 '{DATE} की condition summary में {WELLNESS} लिखकर store करो.',
 '{DATE} च्या condition summary मध्ये {WELLNESS} लिहून store कर.']),
 ('APPOINTMENT_LOOKUP','check_booking_details',[
 'Can you find an appointment bearing the date {DATE} and the time {TIME} in my records?',
 'क्या मेरे रिकॉर्ड में {DATE} तारीख और {TIME} समय वाली मुलाकात मिलती है?',
 'माझ्या नोंदीत {DATE} तारीख आणि {TIME} वेळ असलेली भेट सापडते का?',
 'Records में date {DATE} और time {TIME} वाला appointment मिलता है क्या?',
 'Records मध्ये date {DATE} आणि time {TIME} असलेले appointment सापडते का?']),
 ('MEDICATION_LOOKUP','requested_day_schedule',[
 'For the day {DATE}, look up when I am due to take {M}.',
 '{DATE} वाले दिन मुझे {M} कब लेनी है, वह खोजिए।',
 '{DATE} या दिवशी मला {M} कधी घ्यायची आहे, ते शोधा.',
 '{DATE} वाले दिन {M} लेने का due time look up करो.',
 '{DATE} या दिवशी {M} घेण्याचा due time look up कर.']),
 ('MEDICATION_TAKEN','named_taken_confirmation',[
 'The taken confirmation I want saved is {M}, {TIME}, {DATE}; leave {D} unedited.',
 'मुझे {M}, {TIME}, {DATE} वाली लेने की पुष्टि सहेजनी है; {D} को बिना बदलाव रहने दें।',
 'मला {M}, {TIME}, {DATE} ची घेतल्याची पुष्टी जतन करायची आहे; {D} बदलू नका.',
 'Taken confirmation save करनी है: {M}, {TIME}, {DATE}; {D} unedited रहने दो.',
 'Taken confirmation save करायची आहे: {M}, {TIME}, {DATE}; {D} unedited राहू दे.']),
 ('MEDICATION_SNOOZE','delayed_medicine_only',[
 'Set a further wait of {DURATION} for {M} specifically, without rescheduling {D}.',
 'खास {M} के लिए {DURATION} का और इंतजार रखो, {D} का समय दोबारा मत तय करो।',
 'खास {M} साठी {DURATION} चा आणखी अवधी ठेवा, {D} ची वेळ पुन्हा ठरवू नका.',
 'Specifically {M} के लिए further wait {DURATION}, {D} को reschedule मत करो.',
 'Specifically {M} साठी further wait {DURATION}, {D} ला reschedule करू नको.']),
 ('OUT_OF_SCOPE','resolved_distress_narration',[
 'There is no incident in progress. {PAST}. I am describing something already resolved.',
 'अभी कोई घटना नहीं चल रही। {PAST}। मैं सुलझ चुकी बात का वर्णन कर रही हूँ।',
 'सध्या कोणती घटना सुरू नाही. {PAST}. आधीच सुटलेल्या प्रसंगाचे वर्णन करतेय.',
 'No incident is in progress. {PAST}. Already resolved बात describe कर रही हूँ.',
 'No incident in progress. {PAST}. Already resolved प्रसंग describe करतेय.']),
 ('SOS_REQUEST','immediate_problem_report',[
 'This is a current urgent problem, {DISTRESS}; arrange help without waiting.',
 'यह अभी की तत्काल परेशानी है, {DISTRESS}; बिना रुके मदद बुलाओ।',
 'हा आत्ताचा तातडीचा प्रश्न आहे, {DISTRESS}; न थांबता मदत बोलवा.',
 'Current urgent problem है, {DISTRESS}; help arrange करो बिना waiting.',
 'Current urgent problem आहे, {DISTRESS}; help arrange कर without waiting.']),
 ('CLARIFY','taking_unsure',[
 'My memory of taking {M} is uncertain; I need to clarify the dose status.',
 '{M} लेने की याद साफ नहीं है; खुराक की स्थिति स्पष्ट करनी है।',
 '{M} घेतल्याची आठवण स्पष्ट नाही; डोसची स्थिती स्पष्ट करायची आहे.',
 '{M} लेने की memory uncertain है; dose status clarify करना है.',
 '{M} घेतल्याची memory uncertain आहे; dose status clarify करायचा आहे.'])]}
