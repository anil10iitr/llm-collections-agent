"""
compliance_guard.py — FDCPA/RBI Compliance Guardrails
=======================================================
Every LLM response is filtered through this before being spoken.
Blocks forbidden content and ensures required disclosures.

Based on:
  - US: Fair Debt Collection Practices Act (FDCPA)
  - India: RBI Guidelines on Digital Lending
  - SEA: BSP/OJK Collection Practice Guidelines
"""

import re
from typing import Tuple, List
import logging

logger = logging.getLogger(__name__)

# Phrases that are strictly forbidden in collections
FORBIDDEN_PHRASES = [
    # Threats
    r"will sue you",
    r"take legal action",
    r"send the police",
    r"arrest you",
    r"seize your assets",
    r"garnish your wages",
    r"ruin your credit",
    # Harassment
    r"you are a criminal",
    r"you are a thief",
    r"tell your employer",
    r"tell your family",
    r"contact your references",
    # False urgency / deception
    r"last chance before arrest",
    r"federal case",
    r"federal prosecution",
    r"you will go to jail",
    # Profanity (implicit)
    r"\bstupid\b",
    r"\bidiot\b",
]

# Required Mini Miranda disclosure (FDCPA §807)
MINI_MIRANDA = (
    "This is a communication from a debt collector. "
    "This is an attempt to collect a debt, and any information obtained will be used for that purpose."
)

REQUIRED_AT_START = [MINI_MIRANDA]


class ComplianceGuard:
    """
    Filter LLM responses to ensure regulatory compliance.

    Usage:
        guard = ComplianceGuard()
        safe_text, violations = guard.filter(raw_llm_output)
    """

    def __init__(self, region: str = "us"):
        self.region = region
        self.forbidden_patterns = [re.compile(p, re.IGNORECASE) for p in FORBIDDEN_PHRASES]

    def filter(self, text: str) -> Tuple[str, List[str]]:
        """
        Check text for violations and return clean version.
        Returns (clean_text, list_of_violations).
        """
        violations = []
        clean_text = text

        for pattern in self.forbidden_patterns:
            if pattern.search(text):
                violations.append(f"Forbidden phrase: {pattern.pattern}")
                # Replace with safe alternative
                clean_text = pattern.sub("[REDACTED]", clean_text)

        if violations:
            logger.warning(f"Compliance violations in LLM output: {violations}")
            # Add safe fallback if too much was redacted
            if clean_text.count("[REDACTED]") >= 2:
                clean_text = (
                    "I understand this may be a difficult situation. "
                    "We'd like to help you find a resolution that works for you. "
                    "Can we discuss your payment options?"
                )

        return clean_text, violations

    def requires_mini_miranda(self, turn_count: int, state: str) -> bool:
        """Mini Miranda must be delivered at start of first contact."""
        return turn_count == 1 and state == "greeting"

    def get_mini_miranda(self) -> str:
        return MINI_MIRANDA

    def check_contact_frequency(
        self, borrower_id: str, contacts_today: int, contacts_this_week: int
    ) -> Tuple[bool, str]:
        """
        FDCPA limits: No more than 7 contacts per 7-day period.
        """
        if contacts_today >= 3:
            return False, "Daily contact limit (3) reached"
        if contacts_this_week >= 7:
            return False, "Weekly contact limit (7) reached"
        return True, "OK"
