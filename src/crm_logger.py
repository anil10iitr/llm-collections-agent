"""
CRM Logger — Call Outcome Persistence
=======================================
Logs every call outcome to a JSON store (swap for your CRM API in production:
Salesforce, FreshDesk, custom REST endpoint, etc.)
"""

import json
import os
import logging
from datetime import datetime
from enum import Enum
from dataclasses import asdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.conversation_flow import ConversationSession

logger = logging.getLogger(__name__)


class CallOutcome(str, Enum):
    PTP_RECEIVED        = "ptp_received"        # Promise to Pay confirmed
    PARTIAL_COMMITMENT  = "partial_commitment"  # Some intent but no firm date/amount
    REFUSED             = "refused"             # Borrower refused to engage
    NO_ANSWER           = "no_answer"           # Call dropped or no response
    ESCALATED           = "escalated"           # Transferred to human agent
    WRONG_NUMBER        = "wrong_number"        # Not the borrower
    DISPUTE             = "dispute"             # Borrower disputes the debt


class CRMLogger:
    """
    Persists call sessions to a local JSON log.
    In production: replace write_to_file() with post_to_crm_api().
    """

    def __init__(self, log_dir: str = "outputs/call_logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

    def log_call(self, session: "ConversationSession"):
        """Write call session to disk and print summary."""
        record = {
            "logged_at": datetime.utcnow().isoformat(),
            "borrower_id": session.borrower.borrower_id,
            "account_number": session.borrower.account_number,
            "outstanding_amount": session.borrower.outstanding_amount,
            "currency": session.borrower.currency,
            "days_past_due": session.borrower.days_past_due,
            "strategy_used": session.borrower.strategy.value,
            "outcome": session.outcome.value if session.outcome else "unknown",
            "ptp_date": session.ptp_date,
            "ptp_amount": session.ptp_amount,
            "verified": session.verified,
            "turn_count": session.turn_count,
            "objections_count": len(session.objections_raised),
            "started_at": session.started_at,
            "ended_at": session.ended_at,
            "transcript_turns": len(session.full_transcript),
        }

        # Write per-call file
        filename = f"{session.borrower.borrower_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
        path = os.path.join(self.log_dir, filename)
        with open(path, "w") as f:
            json.dump(record, f, indent=2)

        logger.info(f"Call logged → {path}")
        self._print_summary(record)
        return record

    def _print_summary(self, record: dict):
        logger.info(
            f"  📞 Call Summary | Borrower: {record['borrower_id']} | "
            f"Outcome: {record['outcome'].upper()} | "
            f"PTP: {record['ptp_amount']} on {record['ptp_date']} | "
            f"Turns: {record['turn_count']}"
        )

    def load_all_logs(self) -> list:
        """Load all call logs for reporting."""
        records = []
        for fname in os.listdir(self.log_dir):
            if fname.endswith(".json"):
                with open(os.path.join(self.log_dir, fname)) as f:
                    records.append(json.load(f))
        return records

    def summary_report(self) -> dict:
        """Aggregate statistics across all logged calls."""
        import pandas as pd
        records = self.load_all_logs()
        if not records:
            return {}
        df = pd.DataFrame(records)
        return {
            "total_calls": len(df),
            "ptp_rate": (df["outcome"] == CallOutcome.PTP_RECEIVED.value).mean(),
            "avg_turns": df["turn_count"].mean(),
            "outcomes": df["outcome"].value_counts().to_dict(),
        }
