"""
api/main.py — FastAPI Application
===================================
Endpoints:
  POST /twilio/inbound      ← Twilio webhook for inbound calls
  POST /twilio/gather       ← Twilio speech-recognition callback
  POST /call/outbound       ← Trigger an outbound call
  POST /call/text-demo      ← Text-mode demo (no telephony)
  GET  /health              ← Health check
  GET  /calls/summary       ← Aggregate call outcome report
"""

import os
import logging
from typing import Optional
from datetime import datetime

from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import Response, JSONResponse
from pydantic import BaseModel

from src.conversation_flow import (
    CollectionsConversationEngine,
    ConversationSession,
    BorrowerContext,
    ConversationStrategy,
)
from src.risk_segmentation import RiskSegmentor, BorrowerFeatures
from src.voice_handler import TextToSpeech
from src.crm_logger import CRMLogger

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="LLM Collections Agent API",
    description="AI-powered loan recovery voice agent — by Anil Jhanwar",
    version="1.0.0",
)

# In-memory session store (use Redis in production)
SESSIONS: dict = {}
segmentor = RiskSegmentor(model_path="outputs/models/risk_segmentor.pkl")
crm = CRMLogger()


# ==============================================================================
# Request / Response Models
# ==============================================================================

class OutboundCallRequest(BaseModel):
    borrower_id: str
    name: str
    phone: str
    account_number: str
    outstanding_amount: float
    currency: str = "USD"
    days_past_due: int
    product_type: str = "personal_loan"
    language: str = "en"


class TextDemoRequest(BaseModel):
    borrower_id: str
    name: str
    outstanding_amount: float
    days_past_due: int
    user_message: str
    session_id: Optional[str] = None


# ==============================================================================
# Health & Info
# ==============================================================================

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.get("/calls/summary")
def calls_summary():
    return crm.summary_report()


# ==============================================================================
# Text Demo (no telephony required)
# ==============================================================================

@app.post("/call/text-demo")
def text_demo(req: TextDemoRequest):
    """
    Stateful text-based demo endpoint.
    Send sequential messages using the same session_id to continue a conversation.
    """
    session_id = req.session_id or f"{req.borrower_id}_{int(datetime.utcnow().timestamp())}"

    # Create or retrieve session
    if session_id not in SESSIONS:
        borrower = BorrowerContext(
            borrower_id=req.borrower_id,
            name=req.name,
            first_name=req.name.split()[0],
            account_number="ACC-DEMO-001",
            outstanding_amount=req.outstanding_amount,
            currency="USD",
            days_past_due=req.days_past_due,
            product_type="personal_loan",
            last_payment_date=None,
            previous_ptp_kept=True,
        )

        # Risk segmentation
        features = BorrowerFeatures(
            days_past_due=req.days_past_due,
            outstanding_amount=req.outstanding_amount,
            credit_limit=req.outstanding_amount * 1.5,
            days_since_last_payment=req.days_past_due,
            previous_ptp_count=1,
            previous_ptp_kept_count=1,
            failed_contact_attempts=0,
            hour_of_day=datetime.utcnow().hour,
            day_of_week=datetime.utcnow().weekday(),
            product_type="personal_loan",
        )
        risk_score, strategy, rationale = segmentor.score(features)
        borrower.risk_score = risk_score
        borrower.strategy = strategy

        session = ConversationSession(borrower=borrower)
        engine = CollectionsConversationEngine(session)
        SESSIONS[session_id] = engine

        logger.info(f"New session {session_id} | Strategy: {strategy.value} | {rationale}")
    else:
        engine = SESSIONS[session_id]

    # Get response
    response_text = engine.respond(req.user_message)

    return {
        "session_id": session_id,
        "state": engine.session.state.value,
        "strategy": engine.session.borrower.strategy.value,
        "agent_response": response_text,
        "turn": engine.session.turn_count,
        "verified": engine.session.verified,
        "ptp_date": engine.session.ptp_date,
        "ptp_amount": engine.session.ptp_amount,
        "outcome": engine.session.outcome.value if engine.session.outcome else None,
    }


# ==============================================================================
# Twilio Webhook Handlers
# ==============================================================================

@app.post("/twilio/inbound")
async def twilio_inbound(request: Request):
    """
    Handle incoming call from Twilio.
    Returns TwiML to greet borrower and start speech gathering.
    """
    form = await request.form()
    from_number = form.get("From", "unknown")
    call_sid    = form.get("CallSid", "unknown")

    logger.info(f"Inbound call | From: {from_number} | SID: {call_sid}")

    # In production: look up borrower by phone number from CRM
    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Gather input="speech" action="/twilio/gather?call_sid={call_sid}" 
          speechTimeout="3" language="en-US">
    <Say voice="Polly.Joanna">
      Hello, this is a message regarding your account. 
      This is an attempt to collect a debt.
      Please say your date of birth to verify your identity.
    </Say>
  </Gather>
  <Say>We did not receive a response. Goodbye.</Say>
</Response>"""

    return Response(content=twiml, media_type="application/xml")


@app.post("/twilio/gather")
async def twilio_gather(request: Request, call_sid: str = ""):
    """
    Receive speech input from Twilio Gather, get LLM response, return TwiML.
    """
    form = await request.form()
    speech_result = form.get("SpeechResult", "")

    logger.info(f"Borrower said: '{speech_result}' | SID: {call_sid}")

    if call_sid not in SESSIONS:
        return Response(
            content='<?xml version="1.0" encoding="UTF-8"?><Response><Say>Session expired.</Say><Hangup/></Response>',
            media_type="application/xml"
        )

    engine = SESSIONS[call_sid]
    agent_response = engine.respond(speech_result)

    if engine.session.state.value == "ended":
        twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Say voice="Polly.Joanna">{agent_response}</Say>
  <Hangup/>
</Response>"""
    else:
        twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Gather input="speech" action="/twilio/gather?call_sid={call_sid}" 
          speechTimeout="3" language="en-US">
    <Say voice="Polly.Joanna">{agent_response}</Say>
  </Gather>
  <Say>I didn't hear a response. Goodbye.</Say>
  <Hangup/>
</Response>"""

    return Response(content=twiml, media_type="application/xml")
