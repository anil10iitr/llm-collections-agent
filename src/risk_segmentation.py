"""
Risk Segmentation for Collections
====================================
ML-based borrower scoring to assign the right conversation strategy.

The core insight from production (Grab, IndusInd):
  → A single script for all borrowers leaves 20-30% of recovery on the table.
  → Cooperative borrowers respond to empathy + payment plans.
  → At-risk borrowers respond to clarity + consequences.
  → High-risk borrowers need immediate escalation offers.

Segments:
  GREEN  (low risk, high propensity)  → COOPERATIVE strategy
  AMBER  (medium risk)                → FIRM strategy
  RED    (high risk, low propensity)  → ESCALATION strategy

Features used:
  - Days past due (DPD)
  - Previous PTP kept rate
  - Days since last payment
  - Total outstanding vs credit limit
  - Number of failed contact attempts
  - Time of day / day of week
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, Tuple
import joblib
import logging
from pathlib import Path

from src.enums import ConversationStrategy

logger = logging.getLogger(__name__)

# Thresholds for rule-based fallback (when ML model not available)
DPD_THRESHOLDS = {
    "green": 30,
    "amber": 90,
}


@dataclass
class BorrowerFeatures:
    """Input features for risk segmentation."""
    days_past_due: int
    outstanding_amount: float
    credit_limit: float
    days_since_last_payment: int
    previous_ptp_count: int
    previous_ptp_kept_count: int
    failed_contact_attempts: int
    hour_of_day: int
    day_of_week: int  # 0=Monday
    product_type: str  # "personal_loan", "credit_card", "bnpl"
    is_first_delinquency: bool = False

    def to_array(self) -> np.ndarray:
        product_map = {"personal_loan": 0, "credit_card": 1, "bnpl": 2}
        ptp_keep_rate = (
            self.previous_ptp_kept_count / max(self.previous_ptp_count, 1)
        )
        utilization = min(self.outstanding_amount / max(self.credit_limit, 1), 2.0)
        return np.array([
            self.days_past_due,
            utilization,
            self.days_since_last_payment,
            ptp_keep_rate,
            self.failed_contact_attempts,
            self.hour_of_day,
            self.day_of_week,
            product_map.get(self.product_type, 0),
            int(self.is_first_delinquency),
        ]).reshape(1, -1)


class RiskSegmentor:
    """
    Assigns borrowers to conversation strategy segments.

    In production: uses trained XGBoost model.
    In demo/fallback: uses business rule heuristics.
    """

    FEATURE_NAMES = [
        "days_past_due",
        "utilization_ratio",
        "days_since_last_payment",
        "ptp_keep_rate",
        "failed_contact_attempts",
        "hour_of_day",
        "day_of_week",
        "product_type_encoded",
        "is_first_delinquency",
    ]

    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        if model_path and Path(model_path).exists():
            self.model = joblib.load(model_path)
            logger.info(f"Loaded risk segmentation model from {model_path}")
        else:
            logger.info("No risk model found. Using rule-based segmentation.")

    def score(self, features: BorrowerFeatures) -> Tuple[float, ConversationStrategy, str]:
        """
        Score a borrower and assign conversation strategy.

        Returns:
            risk_score: float 0–1 (1 = highest risk, lowest PTP propensity)
            strategy: ConversationStrategy
            rationale: str (human-readable explanation)
        """
        if self.model is not None:
            return self._ml_score(features)
        else:
            return self._rule_based_score(features)

    def _ml_score(self, features: BorrowerFeatures) -> Tuple[float, ConversationStrategy, str]:
        X = features.to_array()
        risk_score = float(self.model.predict_proba(X)[0, 1])

        if risk_score < 0.35:
            strategy = ConversationStrategy.COOPERATIVE
            rationale = f"Low risk (score={risk_score:.2f}): empathetic approach, offer payment plan"
        elif risk_score < 0.70:
            strategy = ConversationStrategy.FIRM
            rationale = f"Medium risk (score={risk_score:.2f}): clear, structured, emphasize urgency"
        else:
            strategy = ConversationStrategy.ESCALATION
            rationale = f"High risk (score={risk_score:.2f}): offer last-chance resolution, outline next steps"

        return risk_score, strategy, rationale

    def _rule_based_score(self, features: BorrowerFeatures) -> Tuple[float, ConversationStrategy, str]:
        """Heuristic segmentation when ML model is unavailable."""
        score = 0.0
        reasons = []

        # DPD is the strongest signal
        if features.days_past_due <= 30:
            score += 0.1
            reasons.append("early delinquency")
        elif features.days_past_due <= 90:
            score += 0.4
            reasons.append("moderate DPD")
        else:
            score += 0.7
            reasons.append("severe DPD")

        # PTP history
        ptp_keep_rate = features.previous_ptp_kept_count / max(features.previous_ptp_count, 1)
        if ptp_keep_rate < 0.5 and features.previous_ptp_count > 0:
            score += 0.2
            reasons.append("poor PTP history")

        # Failed contacts
        if features.failed_contact_attempts >= 5:
            score += 0.15
            reasons.append("unresponsive")

        # First delinquency = cooperative
        if features.is_first_delinquency:
            score -= 0.15
            reasons.append("first-time delinquent")

        score = min(max(score, 0.0), 1.0)

        if score < 0.35:
            strategy = ConversationStrategy.COOPERATIVE
        elif score < 0.70:
            strategy = ConversationStrategy.FIRM
        else:
            strategy = ConversationStrategy.ESCALATION

        rationale = f"Rule-based (score={score:.2f}): {', '.join(reasons)}"
        return score, strategy, rationale

    def batch_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score a batch of borrowers for campaign prioritization.
        Returns df with added columns: risk_score, strategy, rationale.
        """
        results = []
        for _, row in df.iterrows():
            features = BorrowerFeatures(
                days_past_due=row.get("days_past_due", 0),
                outstanding_amount=row.get("outstanding_amount", 0),
                credit_limit=row.get("credit_limit", 1),
                days_since_last_payment=row.get("days_since_last_payment", 0),
                previous_ptp_count=row.get("previous_ptp_count", 0),
                previous_ptp_kept_count=row.get("previous_ptp_kept_count", 0),
                failed_contact_attempts=row.get("failed_contact_attempts", 0),
                hour_of_day=row.get("hour_of_day", 10),
                day_of_week=row.get("day_of_week", 1),
                product_type=row.get("product_type", "personal_loan"),
                is_first_delinquency=row.get("is_first_delinquency", False),
            )
            score, strategy, rationale = self.score(features)
            results.append({
                "risk_score": score,
                "strategy": strategy.value,
                "rationale": rationale,
            })

        result_df = pd.DataFrame(results)
        return pd.concat([df.reset_index(drop=True), result_df], axis=1)
