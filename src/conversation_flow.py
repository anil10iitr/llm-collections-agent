"""
Collections Agent Conversation Flow
=====================================
LangChain-powered stateful dialogue manager for debt recovery calls.

Conversation States:
  GREETING        → Identify borrower, deliver Mini Miranda
  VERIFICATION    → Confirm identity (DOB / last 4 SSN)
  PRESENTATION    → Present account status and amount owed
  NEGOTIATION     → Offer payment options, collect Promise to Pay (PTP)
  OBJECTION       → Handle common objections (can't afford, wrong person, etc.)
  RESOLUTION      → Confirm PTP date/amount or schedule callback
  CLOSING         → Close call, send SMS confirmation

Strategy variants (driven by risk segmentation):
  COOPERATIVE     → Empathetic, flexible, offer payment plans
  FIRM            → Clear, direct, emphasize consequences
  ESCALATION      → Inform of next steps, offer last resolution opportunity
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional, List, Dict, Any
from datetime import datetime
import logging

from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.enums import ConversationStrategy
from src.compliance_guard import ComplianceGuard
from src.crm_logger import CRMLogger, CallOutcome

logger = logging.getLogger(__name__)


# ==============================================================================
# Data Models
# ==============================================================================

class ConversationState(str, Enum):
    GREETING      = "greeting"
    VERIFICATION  = "verification"
    PRESENTATION  = "presentation"
    NEGOTIATION   = "negotiation"
    OBJECTION     = "objection"
    RESOLUTION    = "resolution"
    CLOSING       = "closing"
    ENDED         = "ended"


@dataclass
class BorrowerContext:
    """All borrower data available to the agent."""
    borrower_id: str
    name: str
    first_name: str
    account_number: str
    outstanding_amount: float
    currency: str
    days_past_due: int
    product_type: str             # "personal_loan", "credit_card", "bnpl"
    last_payment_date: Optional[str]
    previous_ptp_kept: bool       # Did borrower keep their last promise?
    language: str = "en"          # "en", "id", "th"
    risk_score: float = 0.5       # From ML risk segmentation (0=low, 1=high)
    strategy: ConversationStrategy = ConversationStrategy.COOPERATIVE


@dataclass
class ConversationSession:
    """Live session state for one call."""
    borrower: BorrowerContext
    state: ConversationState = ConversationState.GREETING
    verified: bool = False
    ptp_date: Optional[str] = None
    ptp_amount: Optional[float] = None
    outcome: Optional[CallOutcome] = None
    turn_count: int = 0
    objections_raised: List[str] = field(default_factory=list)
    started_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    ended_at: Optional[str] = None
    full_transcript: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["borrower"]["strategy"] = self.borrower.strategy.value
        d["state"] = self.state.value
        return d


# ==============================================================================
# Prompt Loading
# ==============================================================================

PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "prompts")


def load_prompt(filename: str) -> str:
    path = os.path.join(PROMPTS_DIR, filename)
    with open(path) as f:
        return f.read()


def build_system_prompt(session: ConversationSession) -> str:
    """Build the full system prompt, injecting borrower context."""
    base = load_prompt("system_prompt.txt")
    strategy_file = {
        ConversationStrategy.COOPERATIVE:  "cooperative_strategy.txt",
        ConversationStrategy.FIRM:         "firm_strategy.txt",
        ConversationStrategy.ESCALATION:   "escalation_strategy.txt",
    }[session.borrower.strategy]
    strategy_addendum = load_prompt(strategy_file)

    b = session.borrower
    context_block = f"""
BORROWER CONTEXT:
  Name: {b.name}
  Account: {b.account_number}
  Outstanding: {b.currency} {b.outstanding_amount:,.2f}
  Days Past Due: {b.days_past_due}
  Product: {b.product_type}
  Last Payment: {b.last_payment_date or 'None on record'}
  Previous PTP Kept: {'Yes' if b.previous_ptp_kept else 'No'}
  Language: {b.language}
  Risk Score: {b.risk_score:.2f}

CURRENT STATE: {session.state.value}
VERIFICATION STATUS: {'Verified ✓' if session.verified else 'Not yet verified'}
"""
    return f"{base}\n\n{strategy_addendum}\n\n{context_block}"


# ==============================================================================
# Conversation Engine
# ==============================================================================

class CollectionsConversationEngine:
    """
    Main conversation manager. One instance per call session.

    Usage:
        session = ConversationSession(borrower=borrower_data)
        engine = CollectionsConversationEngine(session)
        response = await engine.respond("Hello?")  # or engine.respond_sync(...)
    """

    def __init__(
        self,
        session: ConversationSession,
        model_name: str = "gpt-4o",
        temperature: float = 0.3,
        max_history_turns: int = 20,
    ):
        self.session = session
        self.compliance = ComplianceGuard()
        self.crm = CRMLogger()
        self.memory = ConversationBufferWindowMemory(
            k=max_history_turns,
            return_messages=True,
            memory_key="history",
        )
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    def respond(self, user_input: str) -> str:
        """
        Process one turn of conversation.
        Returns the agent's response text (to be passed to TTS).
        """
        self.session.turn_count += 1

        # Log borrower turn
        self.session.full_transcript.append({
            "role": "borrower",
            "text": user_input,
            "timestamp": datetime.utcnow().isoformat(),
            "state": self.session.state.value,
        })

        # State machine: update conversation state based on context
        self._update_state(user_input)

        # Build messages for LLM
        system_prompt = build_system_prompt(self.session)
        messages = [SystemMessage(content=system_prompt)]

        # Add conversation history
        history = self.memory.load_memory_variables({})
        for msg in history.get("history", []):
            messages.append(msg)

        messages.append(HumanMessage(content=user_input))

        # Generate response
        response = self.llm.invoke(messages)
        raw_response = response.content

        # Compliance filtering
        safe_response, violations = self.compliance.filter(raw_response)
        if violations:
            logger.warning(f"Compliance violations caught: {violations}")

        # Extract intent/PTP from response (simple keyword detection)
        self._extract_ptp_intent(user_input, safe_response)

        # Save to memory
        self.memory.save_context(
            {"input": user_input},
            {"output": safe_response}
        )

        # Log agent turn
        self.session.full_transcript.append({
            "role": "agent",
            "text": safe_response,
            "timestamp": datetime.utcnow().isoformat(),
            "state": self.session.state.value,
        })

        logger.info(f"  Turn {self.session.turn_count} | State: {self.session.state.value} | "
                    f"Borrower: '{user_input[:50]}...' → Agent: '{safe_response[:50]}...'")

        return safe_response

    def _update_state(self, user_input: str):
        """Simple state machine transitions."""
        s = self.session.state
        text_lower = user_input.lower()

        if s == ConversationState.GREETING:
            self.session.state = ConversationState.VERIFICATION

        elif s == ConversationState.VERIFICATION:
            # Assume verified if borrower provided any date or number
            if any(c.isdigit() for c in user_input):
                self.session.verified = True
                self.session.state = ConversationState.PRESENTATION

        elif s == ConversationState.PRESENTATION:
            objection_keywords = ["can't", "cannot", "don't have", "wrong", "not me", "dispute"]
            if any(kw in text_lower for kw in objection_keywords):
                self.session.state = ConversationState.OBJECTION
                self.session.objections_raised.append(user_input)
            else:
                self.session.state = ConversationState.NEGOTIATION

        elif s == ConversationState.OBJECTION:
            # After handling objection, return to negotiation
            self.session.state = ConversationState.NEGOTIATION

        elif s == ConversationState.NEGOTIATION:
            ptp_keywords = ["pay", "payment", "will pay", "okay", "agree", "yes", "sure"]
            end_keywords = ["no", "goodbye", "bye", "hang up", "stop calling"]
            if any(kw in text_lower for kw in ptp_keywords):
                self.session.state = ConversationState.RESOLUTION
            elif any(kw in text_lower for kw in end_keywords):
                self.session.state = ConversationState.CLOSING

        elif s == ConversationState.RESOLUTION:
            self.session.state = ConversationState.CLOSING

        elif s == ConversationState.CLOSING:
            self.session.state = ConversationState.ENDED
            self.session.ended_at = datetime.utcnow().isoformat()
            self._log_outcome()

    def _extract_ptp_intent(self, user_input: str, agent_response: str):
        """Parse Promise-to-Pay date/amount from conversation context."""
        # In production, use a dedicated NER model or structured output prompt
        import re
        amount_match = re.search(r"(\d[\d,]*\.?\d*)", user_input)
        date_patterns = [r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", r"(monday|tuesday|friday|next week|tomorrow)"]

        if amount_match and self.session.state in [
            ConversationState.NEGOTIATION, ConversationState.RESOLUTION
        ]:
            amount = float(amount_match.group(1).replace(",", ""))
            if 0 < amount <= self.session.borrower.outstanding_amount * 1.1:
                self.session.ptp_amount = amount

        for pattern in date_patterns:
            if re.search(pattern, user_input.lower()):
                self.session.ptp_date = "extracted"  # placeholder; use dateparser in production
                break

    def _log_outcome(self):
        """Determine and log final call outcome to CRM."""
        if self.session.ptp_date and self.session.ptp_amount:
            outcome = CallOutcome.PTP_RECEIVED
        elif self.session.ptp_date or self.session.ptp_amount:
            outcome = CallOutcome.PARTIAL_COMMITMENT
        elif self.session.turn_count < 3:
            outcome = CallOutcome.NO_ANSWER
        else:
            outcome = CallOutcome.REFUSED

        self.session.outcome = outcome
        self.crm.log_call(self.session)
        logger.info(f"  Call outcome: {outcome.value}")

    def get_opening_message(self) -> str:
        """Generate the agent's opening message (before borrower speaks)."""
        b = self.session.borrower
        return self.respond(f"[CALL CONNECTED — borrower picked up]")
