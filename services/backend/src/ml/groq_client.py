"""
Project Pukar - Groq Online Teacher & Semantic Triage Client
============================================================

Provides high-fidelity crisis semantic triage, entity extraction, and structured
reasoning using cloud LLM (Llama-3 on Groq).

Key Design Tenets:
1. Strict Typed JSON: Validates outputs into `GroqTriageResult` (severity, category, urgency 1-5, entities, rationale, confidence).
2. Robust JSON Repair: Automatically strips markdown fences and repairs malformed/partial JSON payloads.
3. Strict Timeout & Retries: 2.0s timeout with bounded exponential-backoff retries.
4. Latency & Token Telemetry: Structured logging of latency (ms) and token utilization.
5. Externalized Prompt: Reads domain severity/category rubrics from `ml/configs/groq_prompt.txt`.
6. Graceful Degradation: Never raises unhandled exceptions into dispatch pipelines.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .contracts import Category, EmergencyCategory, GroqTriageResult, Severity, SeverityLevel

load_dotenv()

logger = logging.getLogger("pukar.ml.groq_client")


class GroqClient:
    """
    Online semantic triage teacher powered by Groq LLM API.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        prompt_path: str | Path | None = None,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        
        # Timeout and retries configuration
        env_timeout = os.getenv("GROQ_TIMEOUT_SECONDS")
        self.timeout = float(timeout if timeout is not None else (env_timeout if env_timeout else 2.0))
        
        env_retries = os.getenv("GROQ_MAX_RETRIES")
        self.max_retries = int(max_retries if max_retries is not None else (env_retries if env_retries else 2))
        
        # Load externalized prompt
        self.prompt_path = self._resolve_prompt_path(prompt_path)
        self.system_prompt = self._load_system_prompt()

        self._client = None
        if self.api_key:
            try:
                from groq import Groq
                self._client = Groq(
                    api_key=self.api_key,
                    timeout=self.timeout,
                    max_retries=0,  # We manage explicit application-level retry/backoff
                )
            except Exception as e:
                logger.warning(f"Groq SDK client initialization deferred/failed: {e}")

    def _resolve_prompt_path(self, custom_path: str | Path | None) -> Path:
        if custom_path:
            return Path(custom_path)

        candidates = [
            Path(__file__).parent / "configs" / "groq_prompt.txt",
            Path(__file__).resolve().parents[4] / "ml" / "configs" / "groq_prompt.txt",
            Path("ml/configs/groq_prompt.txt"),
        ]
        for p in candidates:
            if p.exists():
                return p
        return candidates[0]

    def _load_system_prompt(self) -> str:
        if self.prompt_path and self.prompt_path.exists():
            try:
                with open(self.prompt_path, encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        return content
            except Exception as e:
                logger.warning(f"Could not read prompt from {self.prompt_path}: {e}")

        # Fallback default prompt if file missing
        return (
            "You are the Crisis Intelligence Triage Engine for Project Pukar (Emergency Mesh SOS Platform). "
            "Analyze the given emergency message (English, Hindi, or Hinglish). "
            "Output actionable dispatcher rationale and strictly valid JSON matching this schema:\n"
            "{\n"
            '  "severity": "info" | "warn" | "critical",\n'
            '  "category": "rescue" | "medical" | "fire" | "shelter" | "other",\n'
            '  "urgency": 1 | 2 | 3 | 4 | 5,\n'
            '  "entities": [<list of strings>],\n'
            '  "rationale": "<actionable operational dispatcher rationale>",\n'
            '  "confidence": <float 0.0 to 1.0>\n'
            "}"
        )

    def is_available(self) -> bool:
        """Returns True if a configured Groq client is ready."""
        return bool(self._client and self.api_key)

    def triage(self, text: str) -> GroqTriageResult:
        """
        Executes semantic triage on decrypted SOS distress message.
        Returns validated GroqTriageResult Pydantic model.
        """
        raw_dict = self.analyze_message(text)
        return GroqTriageResult(
            severity=raw_dict["severity"],
            category=raw_dict["category"],
            urgency=raw_dict["urgency"],
            entities=raw_dict["entities"],
            rationale=raw_dict["rationale"],
            confidence=raw_dict["confidence"],
        )

    def analyze_message(self, text: str) -> dict[str, Any]:
        """
        Core inference method called by backend pipelines and PriorityEngine.
        Returns a dictionary compatible with PriorityEngine and contracts.py.
        """
        if not text or not str(text).strip():
            return self._fallback_response("Empty distress text provided")

        if not self.is_available():
            return self._fallback_response("Groq API unavailable or unconfigured - fallback to rule scoring")

        clean_text = str(text).strip()
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            t_start = time.perf_counter()
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": f"EMERGENCY SOS MESSAGE:\n'''{clean_text}'''"},
                    ],
                    temperature=0.1,
                    max_tokens=300,
                    response_format={"type": "json_object"},
                    timeout=self.timeout,
                )
                latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

                # Extract token telemetry
                usage = getattr(response, "usage", None)
                prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
                completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
                total_tokens = getattr(usage, "total_tokens", 0) if usage else 0

                logger.info(
                    "Groq triage success | model=%s | latency_ms=%.1f | prompt_tokens=%d | completion_tokens=%d | total_tokens=%d",
                    self.model,
                    latency_ms,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                )

                raw_content = response.choices[0].message.content or "{}"
                return self._parse_and_validate_response(raw_content, latency_ms=latency_ms)

            except Exception as e:
                latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                last_error = e
                logger.warning(
                    "Groq attempt %d/%d failed | latency_ms=%.1f | error=%s",
                    attempt + 1,
                    self.max_retries + 1,
                    latency_ms,
                    e,
                )
                if attempt < self.max_retries:
                    # Exponential backoff: 0.1s, 0.2s
                    time.sleep(0.1 * (2 ** attempt))

        return self._fallback_response(f"Groq invocation failed ({last_error!s}) - graceful fallback active")

    def _parse_and_validate_response(self, raw_content: str, latency_ms: float = 0.0) -> dict[str, Any]:
        """
        Parses, repairs, and strictly validates raw LLM output against contracts.
        """
        parsed: dict[str, Any] = self._repair_json(raw_content)

        # 1. Sanitize Severity
        raw_sev = str(parsed.get("severity", "warn")).strip().lower()
        sev = self._coerce_severity(raw_sev)

        # 2. Sanitize Category
        raw_cat = str(parsed.get("category", "other")).strip().lower()
        cat = self._coerce_category(raw_cat)

        # 3. Sanitize Urgency (1 to 5)
        raw_urgency = parsed.get("urgency")
        if raw_urgency is None:
            raw_urgency = parsed.get("urgency_score")
            if raw_urgency is not None:
                # Convert 0-100 scale to 1-5 scale
                urgency = max(1, min(5, int(round(float(raw_urgency) / 20.0))))
            else:
                urgency = 5 if sev == Severity.CRITICAL else (3 if sev == Severity.WARN else 1)
        else:
            try:
                urgency = max(1, min(5, int(raw_urgency)))
            except (ValueError, TypeError):
                urgency = 3

        # Urgency score on 0-100 scale for priority engine
        urgency_score_mapping = {1: 20, 2: 40, 3: 60, 4: 80, 5: 100}
        urgency_score = urgency_score_mapping.get(urgency, urgency * 20)

        # 4. Sanitize Confidence
        try:
            confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.85))))
        except (ValueError, TypeError):
            confidence = 0.80

        # 5. Sanitize Entities
        raw_entities = parsed.get("entities", [])
        if isinstance(raw_entities, list):
            entities = [str(item).strip() for item in raw_entities if str(item).strip()]
        elif isinstance(raw_entities, str) and raw_entities.strip():
            entities = [raw_entities.strip()]
        else:
            entities = []

        # 6. Sanitize Rationale
        rationale = str(parsed.get("rationale", "")).strip()
        if not rationale:
            rationale = f"Operational triage: {sev.value.upper()} urgency ({urgency}/5) in domain {cat.value}."

        # 7. Derived flags for PriorityEngine compatibility
        entities_text = " ".join(entities).lower()
        is_trapped = bool(parsed.get("is_trapped", False)) or any(
            k in entities_text or k in rationale.lower() for k in ["trapped", "fase", "rubble", "collapse", "debris"]
        )
        has_medical_need = bool(parsed.get("has_medical_need", False)) or any(
            k in entities_text or k in rationale.lower() for k in ["bleeding", "injury", "unconscious", "fracture", "medical"]
        )
        vulnerable_victims = bool(parsed.get("vulnerable_victims", False)) or any(
            k in entities_text or k in rationale.lower() for k in ["child", "infant", "pregnant", "elderly", "baby", "dadi", "buzurg"]
        )

        return {
            "severity": SeverityLevel(sev.value),
            "category": EmergencyCategory(cat.value),
            "urgency": urgency,
            "urgency_score": urgency_score,
            "confidence": round(confidence, 4),
            "entities": entities,
            "rationale": rationale,
            "is_trapped": is_trapped,
            "has_medical_need": has_medical_need,
            "vulnerable_victims": vulnerable_victims,
            "latency_ms": latency_ms,
        }

    def _repair_json(self, text: str) -> dict[str, Any]:
        """
        Attempts direct JSON parsing, then applies regex extraction and sanitization repairs.
        """
        cleaned = text.strip()

        # Remove markdown code fences if present (```json ... ```)
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        # 1. Direct parse attempt
        try:
            return json.loads(cleaned)
        except Exception:
            pass

        # 2. Extract outermost JSON object { ... }
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            candidate = match.group(0)
            try:
                return json.loads(candidate)
            except Exception:
                # Remove trailing commas before closing braces
                fixed = re.sub(r",\s*([\}\]])", r"\1", candidate)
                try:
                    return json.loads(fixed)
                except Exception:
                    pass

        logger.warning(f"Failed to repair JSON output: {text[:100]}... using safe recovery")
        return {}

    def _coerce_severity(self, raw_sev: str) -> Severity:
        sev_map = {
            "critical": Severity.CRITICAL,
            "high": Severity.CRITICAL,
            "severe": Severity.CRITICAL,
            "extreme": Severity.CRITICAL,
            "warn": Severity.WARN,
            "warning": Severity.WARN,
            "medium": Severity.WARN,
            "moderate": Severity.WARN,
            "urgent": Severity.WARN,
            "info": Severity.INFO,
            "low": Severity.INFO,
            "informational": Severity.INFO,
            "safe": Severity.INFO,
        }
        return sev_map.get(raw_sev, Severity.WARN)

    def _coerce_category(self, raw_cat: str) -> Category:
        cat_map = {
            "rescue": Category.RESCUE,
            "trapped": Category.RESCUE,
            "flood": Category.RESCUE,
            "evacuation": Category.RESCUE,
            "medical": Category.MEDICAL,
            "injury": Category.MEDICAL,
            "health": Category.MEDICAL,
            "ambulance": Category.MEDICAL,
            "fire": Category.FIRE,
            "blast": Category.FIRE,
            "explosion": Category.FIRE,
            "gas": Category.FIRE,
            "shelter": Category.SHELTER,
            "food": Category.SHELTER,
            "water": Category.SHELTER,
            "ration": Category.SHELTER,
            "blanket": Category.SHELTER,
            "other": Category.OTHER,
            "hazard": Category.OTHER,
            "safe": Category.OTHER,
        }
        return cat_map.get(raw_cat, Category.OTHER)

    def _fallback_response(self, reason: str) -> dict[str, Any]:
        """
        Resilient default response guaranteeing zero crashes in downstream dispatch.
        """
        return {
            "severity": SeverityLevel.WARN,
            "category": EmergencyCategory.OTHER,
            "urgency": 3,
            "urgency_score": 50,
            "confidence": 0.5,
            "entities": [],
            "rationale": reason,
            "is_trapped": False,
            "has_medical_need": False,
            "vulnerable_victims": False,
            "latency_ms": 0.0,
        }
