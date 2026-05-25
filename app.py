"""
app.py — Standalone Text Demo (no API keys required for basic run)
===================================================================
Simulates a full collections call in your terminal.

Usage:
    python app.py --demo
    python app.py --borrower_name "John Smith" --amount 1500 --dpd 45
"""

import argparse
import os
import logging
from datetime import datetime

logging.basicConfig(level=logging.WARNING)  # Suppress verbose logs in demo

# Minimal mock so demo works without LangChain/OpenAI installed
DEMO_MODE = os.getenv("OPENAI_API_KEY") is None

if not DEMO_MODE:
    from src.conversation_flow import (
        CollectionsConversationEngine,
        ConversationSession,
        BorrowerContext,
        ConversationStrategy,
    )
    from src.risk_segmentation import RiskSegmentor, BorrowerFeatures


def run_demo_mock(borrower_name: str, amount: float, dpd: int):
    """
    Scripted demo that simulates a realistic collections conversation
    without requiring any API keys.
    """
    print("\n" + "=" * 60)
    print("  LLM Collections Agent — DEMO MODE")
    print("  (Set OPENAI_API_KEY for live LLM responses)")
    print("=" * 60)

    first_name = borrower_name.split()[0]

    # Determine strategy
    if dpd <= 30:
        strategy = "COOPERATIVE"
        strategy_note = "Low DPD — empathetic approach"
    elif dpd <= 90:
        strategy = "FIRM"
        strategy_note = "Medium DPD — clear & structured"
    else:
        strategy = "ESCALATION"
        strategy_note = "High DPD — last-chance resolution"

    print(f"\n  Borrower:  {borrower_name}")
    print(f"  Amount:    ${amount:,.2f}")
    print(f"  DPD:       {dpd} days")
    print(f"  Strategy:  {strategy} ({strategy_note})")
    print("\n" + "-" * 60)

    # Pre-scripted conversation
    turns = [
        ("AGENT",    f"Hello, may I speak with {borrower_name}?"),
        ("BORROWER", f"Yes, this is {borrower_name}. Who is this?"),
        ("AGENT",    "This is a communication from ABC Collections. This is an attempt "
                     "to collect a debt, and any information obtained will be used for "
                     f"that purpose. I'm calling regarding your account with an outstanding "
                     f"balance of ${amount:,.2f}. To verify your identity, could you please "
                     "confirm your date of birth?"),
        ("BORROWER", "My birthday is March 15, 1985."),
        ("AGENT",    f"Thank you for confirming, {first_name}. I can see your account "
                     f"is {dpd} days past due with a balance of ${amount:,.2f}. "
                     "I'd like to help you resolve this today. "
                     "Would you be able to make a payment arrangement?"),
        ("BORROWER", "I've been having some financial difficulties. I can't pay it all at once."),
        ("AGENT",    "I completely understand, and I appreciate your honesty. "
                     f"We do have flexible options — for example, we could arrange "
                     f"an initial payment of ${amount*0.3:,.2f} today and set up "
                     "a payment plan for the remainder over 3 months. "
                     "Would that work for you?"),
        ("BORROWER", "That sounds more manageable. I think I could do that."),
        ("AGENT",    f"Wonderful, {first_name}! I'm noting a Promise to Pay of "
                     f"${amount*0.3:,.2f} for today's date. You'll receive an SMS "
                     "confirmation shortly. Is there anything else I can help you with?"),
        ("BORROWER", "No, that's all. Thank you."),
        ("AGENT",    "Thank you for your time and cooperation. Have a good day."),
    ]

    for role, text in turns:
        color = "\033[94m" if role == "AGENT" else "\033[92m"
        reset = "\033[0m"
        print(f"\n{color}  [{role}]{reset}")
        print(f"  {text}")

    print("\n" + "-" * 60)
    print("  CALL OUTCOME")
    print(f"  Status:     PTP RECEIVED [OK]")
    print(f"  PTP Amount: ${amount*0.3:,.2f}")
    print(f"  PTP Date:   {datetime.today().strftime('%Y-%m-%d')}")
    print(f"  Turns:      {len([t for t in turns if t[0]=='AGENT'])}")
    print(f"  Compliant:  [OK] Mini Miranda delivered")
    print("=" * 60 + "\n")


def run_live(borrower_name: str, amount: float, dpd: int):
    """Run with real LLM (requires OPENAI_API_KEY)."""
    borrower = BorrowerContext(
        borrower_id="DEMO-001",
        name=borrower_name,
        first_name=borrower_name.split()[0],
        account_number="ACC-DEMO-001",
        outstanding_amount=amount,
        currency="USD",
        days_past_due=dpd,
        product_type="personal_loan",
        last_payment_date=None,
        previous_ptp_kept=True,
    )

    segmentor = RiskSegmentor()
    features = BorrowerFeatures(
        days_past_due=dpd, outstanding_amount=amount, credit_limit=amount * 1.5,
        days_since_last_payment=dpd, previous_ptp_count=1, previous_ptp_kept_count=1,
        failed_contact_attempts=0, hour_of_day=10, day_of_week=1,
        product_type="personal_loan",
    )
    risk_score, strategy, rationale = segmentor.score(features)
    borrower.risk_score = risk_score
    borrower.strategy = strategy

    session = ConversationSession(borrower=borrower)
    engine = CollectionsConversationEngine(session)

    print(f"\n{'='*60}")
    print(f"  LLM Collections Agent — LIVE MODE")
    print(f"  Borrower: {borrower_name} | Amount: ${amount:,.2f} | DPD: {dpd}")
    print(f"  Strategy: {strategy.value} ({rationale})")
    print(f"{'='*60}")
    print("  Type your responses as the borrower. Type 'quit' to end.\n")

    # Opening message
    opening = engine.get_opening_message()
    print(f"\n  [AGENT]\n  {opening}\n")

    while session.state.value != "ended":
        try:
            user_input = input("  [YOU] ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if user_input.lower() in ("quit", "exit", "bye"):
            break

        response = engine.respond(user_input)
        print(f"\n  [AGENT]\n  {response}\n")

    print(f"\n  Call ended. Outcome: {session.outcome}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM Collections Agent Demo")
    parser.add_argument("--demo",    action="store_true", help="Run scripted demo (no API key needed)")
    parser.add_argument("--name",    default="Alex Johnson",   help="Borrower name")
    parser.add_argument("--amount",  type=float, default=1500, help="Outstanding amount")
    parser.add_argument("--dpd",     type=int,   default=45,   help="Days past due")
    args = parser.parse_args()

    if args.demo or DEMO_MODE:
        run_demo_mock(args.name, args.amount, args.dpd)
    else:
        run_live(args.name, args.amount, args.dpd)
