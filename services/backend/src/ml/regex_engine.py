"""
Project Pukar - Deterministic Regex Engine
Shared rule evaluator running identical regex configurations across on-device fallback and backend ingestion.
"""

import re
from pathlib import Path
from typing import Any

import yaml

from .contracts import EmergencyCategory, SeverityLevel


class RegexEngine:
    def __init__(self, config_path: str | None = None):
        if config_path is None:
            # Look in local configs directory or fallback to parent ml configs
            default_local = Path(__file__).parent / "configs" / "regex_rules.yaml"
            default_ml = Path(__file__).resolve().parents[4] / "ml" / "configs" / "regex_rules.yaml"
            if default_local.exists():
                config_path = str(default_local)
            elif default_ml.exists():
                config_path = str(default_ml)
            else:
                config_path = str(default_local)
        
        self.config_path = Path(config_path)
        self.rules: list[dict[str, Any]] = []
        self.compiled_rules: list[tuple[dict[str, Any], re.Pattern]] = []
        self._load_rules()

    def _load_rules(self) -> None:
        if not self.config_path.exists():
            # Fallback baseline rules in case config file is absent
            self.rules = [
                {
                    "id": "crit_emergency_fallback",
                    "pattern": r"(?i)\b(trapped|buried|fire|bleeding|drowning|fase|aag|khoon|मदद|फंसे)\b",
                    "score": 90,
                    "severity": "critical",
                    "category": "rescue",
                    "description": "Fallback emergency keywords"
                }
            ]
        else:
            with open(self.config_path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
                self.rules = data.get("rules", [])

        self.compiled_rules = []
        for r in self.rules:
            try:
                pattern = re.compile(r["pattern"], re.IGNORECASE | re.UNICODE)
                self.compiled_rules.append((r, pattern))
            except Exception as e:
                print(f"[RegexEngine] Warning: Failed to compile rule {r.get('id')}: {e}")

    def evaluate(self, text: str) -> dict[str, Any]:
        """
        Evaluates input text against all compiled regex patterns.
        Returns score (0-100), matched rule IDs, highest severity, and predicted category.
        """
        if not text or not text.strip():
            return {
                "score": 0,
                "severity": SeverityLevel.INFO,
                "category": EmergencyCategory.OTHER,
                "matched_rules": [],
            }

        matched = []
        highest_score = 0
        selected_category = EmergencyCategory.OTHER
        selected_severity = SeverityLevel.INFO

        for rule, pattern in self.compiled_rules:
            if pattern.search(text):
                rule_score = int(rule.get("score", 0))
                rule_id = rule.get("id", "unknown")
                rule_sev = SeverityLevel(rule.get("severity", "info"))
                rule_cat = EmergencyCategory(rule.get("category", "other"))

                matched.append(rule_id)
                if rule_score > highest_score:
                    highest_score = rule_score
                    selected_category = rule_cat
                    selected_severity = rule_sev

        # If no explicit rule matched, determine baseline
        if not matched:
            highest_score = 15
            selected_severity = SeverityLevel.INFO
            selected_category = EmergencyCategory.OTHER

        return {
            "score": min(100, max(0, highest_score)),
            "severity": selected_severity,
            "category": selected_category,
            "matched_rules": matched,
        }
