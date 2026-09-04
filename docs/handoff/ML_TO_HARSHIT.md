# Project Pukar — Backend ML Ingestion Integration Guide (For Harshit)

**Target Engineer:** Harshit (Cloud Backend & Ingestion Lead)  
**Author:** Rishabh Rana (ML & Intelligence Lead)  
**Primary Seam:** [`services/backend/src/ml/scorer.py`](../../services/backend/src/ml/scorer.py) · [`services/backend/src/ml/contracts.py`](../../services/backend/src/ml/contracts.py)  
**Status:** Frozen Production Spec — Complete & Verified  

---

## 1. Executive Summary & Seam Architecture

When a mesh radio packet arrives at the Cloud Gateway, Harshit's ingestion pipeline:
1. Verifies the cryptographic signature over the packet header and encrypted body.
2. Decrypts the end-to-end encrypted distress text payload.
3. **Calls `score()`**, passing the verified packet dict/header and decrypted plaintext.

```
┌────────────────────────────────────────────────────────────────────────┐
│               HARSHIT'S DOMAIN (Cloud Ingestion Pipeline)              │
│                                                                        │
│ 1. Gateway Mesh Ingestion  ──> Packet arrived via LoRa / BLE Relay     │
│ 2. Signature Verification  ──> Validate Ed25519 origin digital signature│
│ 3. Payload Decryption      ──> AES-GCM Decrypt to Plaintext String     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    │ Invokes ML Seam:
                                    ▼ score(packet, decrypted_text, ...)
┌────────────────────────────────────────────────────────────────────────┐
│                 RISHABH'S DOMAIN (ML Intelligence Core)                │
│                                                                        │
│ 1. Origin Ingestion        ──> Ingest signed on-device ML telemetry    │
│ 2. Server-side Recompute   ──> Run RegexEngine on decrypted plaintext  │
│ 3. Semantic Triage         ──> Groq Teacher LLM (async, 2s timeout)   │
│ 4. Priority Fusion Engine  ──> Weighted multi-signal fusion (0-100)    │
│ 5. Safe Response Contract  ──> Immutable ScoreResult Pydantic model    │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Public Seam Interface: `score()`

### Function Signature
```python
from services.backend.src.ml.scorer import score
from services.backend.src.ml.contracts import (
    ScoreResult, 
    Severity, 
    Category,
    SignedSOSHeader,
    DecryptedSOSPayload
)

result: ScoreResult = score(
    packet: dict | SignedSOSHeader,
    decrypted_text: str | DecryptedSOSPayload,
    corroborating_reports_count: int = 0,
    hours_elapsed: float = 0.0
)
```

### Parameter Documentation
| Parameter | Type | Required | Description |
| :--- | :---: | :---: | :--- |
| **`packet`** | `dict` or `SignedSOSHeader` | **Yes** | The verified packet header containing on-device telemetry (`severity`, `regex_score`, `local_model_score`, `confidence`, `category`, `language`, `timestamp`). |
| **`decrypted_text`** | `str` or `DecryptedSOSPayload` | **Yes** | The plaintext distress message string (e.g. `"Building collapse 3 people trapped under debris"`). |
| **`corroborating_reports_count`** | `int` | No (default `0`) | Number of other verified distress calls received within the same geospatial cluster. |
| **`hours_elapsed`** | `float` | No (default `0.0`) | Time in hours since message creation at origin (used for temporal decay / urgency escalation). |

---

## 3. Data Contracts & Pydantic Schemas

Import all models directly from `services.backend.src.ml.contracts`:

### Output Model: `ScoreResult`
```python
class ScoreResult(BaseModel):
    severity: Severity       # Severity.INFO ("info") | Severity.WARN ("warn") | Severity.CRITICAL ("critical")
    priority: int            # Calibrated dispatch priority integer: 0 to 100
    category: Category       # Category.RESCUE | MEDICAL | FIRE | SHELTER | OTHER
    confidence: float        # Unified triage confidence score: 0.0 to 1.0
    reasoning: dict          # Fully transparent auditable reasoning payload
```

### Full JSON Output Structure
```json
{
  "severity": "critical",
  "priority": 88,
  "category": "rescue",
  "confidence": 0.89,
  "reasoning": {
    "per_factor_breakdown": {
      "regex_contribution": 18.0,
      "local_model_contribution": 17.0,
      "groq_contribution": 31.5,
      "corroboration_bonus": 8.0,
      "vulnerability_bonus": 10.0,
      "time_decay_factor": 1.0
    },
    "why_critical_bullets": [
      "High density of emergency/rescue keywords in message body",
      "On-device neural model evaluated high distress level (score: 85/100)",
      "Groq cloud triage engine confirmed critical operational urgency (level: 5/5)",
      "Report corroborated by 3 nearby distress signals in geospatial cluster"
    ],
    "disagreement_detected": false,
    "disagreement_reason": null,
    "origin_severity": "critical",
    "origin_regex_score": 90,
    "origin_local_model_score": 85,
    "origin_confidence": 0.88,
    "origin_category": "rescue",
    "server_regex_score": 90,
    "groq_urgency": 5,
    "groq_rationale": "High-urgency flood rescue request with physical entrapment.",
    "matched_rules": ["crit_flood_level", "crit_rescue_boat"],
    "extracted_entities": ["flood", "boat", "entrapment"]
  }
}
```

---

## 4. Key Guarantees & SLAs for Backend Engineering

### Guarantee 1: The Zero-Exception SLA (Never Raises)
`score()` is guaranteed to **never raise an unhandled exception into Harshit's pipeline**:
- Corrupted inputs, unexpected keys, or missing headers are automatically assigned safe fallbacks.
- If Groq cloud API experiences network timeouts, 5xx errors, or rate limits, `score()` transparently falls back to on-device + rule-based fusion in $< 5\text{ ms}$.
- Fallback status is recorded cleanly in `reasoning["groq_fallback"] = true`.

### Guarantee 2: Trusted-but-Reverified Origin Telemetry
The on-device ML outputs (`severity`, `regex_score`, `local_model_score`, `category`) were generated on the victim's phone and signed at origin. The backend treats them as high-integrity baseline signals, while immediately re-verifying them against:
- High-precision server-side regex keyword rules (`RegexEngine`).
- Deep semantic triage from Groq.
- **Disagreement Detection:** If the on-device `local_model_score` significantly diverges from the server regex score (delta $\ge 30$ points), `disagreement_detected` is flagged `true` with diagnostic explanations in `disagreement_reason`.

### Guarantee 3: Anti-Inflation Corroboration Guard
- When Harshit's clustering layer groups multiple packets from the same incident, pass `corroborating_reports_count=N`.
- Duplicate reports do **not** linearly inflate priority: `PriorityEngine` applies logarithmic scaling capped at a maximum of $+15.0$ points (`max_corroboration_bonus` in `priority.yaml`).

### Guarantee 4: Fully Externalized Configuration (No Magic Numbers)
All weights, thresholds, saturation caps, and Groq prompts are externalized:
- **`ml/configs/priority.yaml`**: Fusion weights ($w_{\text{severity}}=0.20$, $w_{\text{regex}}=0.20$, $w_{\text{local\_model}}=0.20$, $w_{\text{groq}}=0.35$), corroboration caps, vulnerability bonuses, and thresholds.
- **`ml/configs/groq_prompt.txt`**: Standardized disaster triage rubric prompt.

---

## 5. End-to-End Ingestion Calling Example

Here is how Harshit integrates `score()` in the ingestion handler:

```python
from services.backend.src.ml.scorer import score
from services.backend.src.ml.contracts import ScoreResult, Severity

def process_decrypted_packet(packet_header: dict, decrypted_body: str, cluster_count: int = 1):
    """
    Called by Harshit's pipeline after Ed25519 signature verification 
    and AES-GCM payload decryption succeed.
    """
    # 1. Invoke the ML Scoring Seam
    score_result: ScoreResult = score(
        packet=packet_header,
        decrypted_text=decrypted_body,
        corroborating_reports_count=cluster_count,
        hours_elapsed=0.0
    )

    # 2. Access high-level triage fields
    print(f"Assigned Severity: {score_result.severity}")      # 'critical', 'warn', 'info'
    print(f"Dispatch Priority: {score_result.priority}/100")   # e.g., 88
    print(f"Assigned Category: {score_result.category}")      # 'rescue', 'medical', etc.

    # 3. Check for telemetry disagreements (e.g. compromised/degraded phone model)
    if score_result.reasoning.get("disagreement_detected"):
        log_security_alert(score_result.reasoning.get("disagreement_reason"))

    # 4. Forward UI transparency bullets to Dispatcher Dashboard (Arnav)
    ui_bullets = score_result.reasoning.get("why_critical_bullets", [])
    
    # 5. Persist to Postgres / Dispatch Queue
    save_to_database(
        severity=score_result.severity.value,
        priority=score_result.priority,
        category=score_result.category.value,
        confidence=score_result.confidence,
        reasoning=score_result.reasoning
    )
```

---

## 6. Integration Checklist for Harshit

- [ ] Import `score` and `ScoreResult` from `services.backend.src.ml`.
- [ ] Ensure `GROQ_API_KEY` is set in the backend `.env` (system gracefully falls back if unset).
- [ ] Pass `corroborating_reports_count` from spatial clustering engine.
- [ ] Feed `score_result.reasoning["why_critical_bullets"]` directly to the dispatcher incident view.
- [ ] Run backend unit tests: `pytest services/backend/tests/` to verify ingestion integration.
