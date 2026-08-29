# Project Pukar — Dataset Labeling & Severity Rubric

**Domain:** Crisis NLP & SOS Message Classification  
**Target Languages:** English, Hindi (Devanagari script), and Hinglish (Romanized Hindi)

---

## 1. Severity Classification Rubric

| Severity Level | Score Range | Description & Criteria | Typical Examples |
| :--- | :--- | :--- | :--- |
| **`critical`** | **75 – 100** | **Direct & immediate threat to human life.** Victims trapped under debris, active structural collapse, severe drowning risk, active major fire, heavy arterial bleeding, cardiac arrest, infant/pregnant victim in active hazard. Action required within minutes. | • *"Roof collapsed, 2 family members buried under rubble!"*<br>• *"पानी छत तक पहुंच गया है, हम 4 लोग फंसे हैं बचाओ"*<br>• *"Severe bleeding from head after wall fell, unconscious"* |
| **`warn`** | **35 – 74** | **Urgent distress or deteriorating conditions without instant life threat.** Rapid water ingress, rising floodwaters, essential medicine/insulin depletion, power outage >24h with sick person, structural wall cracks, food/drinking water exhausted. | • *"Water entering ground floor, need boat for evacuation tomorrow"*<br>• *"Ghar me ration aur peene ka pani khatam ho gaya"*<br>• *"Diabetic elderly patient out of insulin"* |
| **`info`** | **0 – 34** | **Informational, safe status, or non-urgent inquiries.** Reassurance messages ("we reached high ground"), logistics inquiries, general weather questions, non-critical status updates. | • *"Reached safety camp at government school, all 5 of us safe"*<br>• *"Sab theek hai yahan, water level receding"*<br>• *"Is road towards highway open?"* |

---

## 2. Emergency Category Taxonomy

1. **`rescue`**: Trapped persons, evacuation needs, flood/debris rescue, collapsed structures.
2. **`medical`**: Injuries, burns, fractures, bleeding, medicine/oxygen shortages, unconscious victims.
3. **`fire`**: Structural fires, cylinder blasts, electrical fires, hazardous smoke/gas leaks.
4. **`shelter`**: Displacement, food/potable water shortages, sanitation, emergency housing.
5. **`hazard`**: Blocked roads, downed power lines, compromised dams/bridges, landslides.
6. **`other`**: Status check-ins, informational updates, general coordination.

---

## 3. Multilingual Guidelines
- **Code-mixing:** Hinglish sentences must be labeled according to emergency intent rather than language syntax.
- **Urgency modifiers:** Words like *'urgent'*, *'turant'*, *'jaldi'*, *'fatafat'*, *'emergency'* amplify severity score by +10 to +15.
- **Corroboration markers:** Clustered mentions of landmarks, cross streets, or building names must be extracted into entity metadata.
