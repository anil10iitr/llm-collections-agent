# LLM Collections Agent — AI-Powered Loan Recovery Voice System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.2%2B-green)](https://langchain.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-teal)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Built by Anil Jhanwar** — Led end-to-end design and deployment of a production AI voice agent for collections at a large fintech, achieving $4M impact with 8% improvement in early-stage recovery rates. Deployed across 3 languages in Southeast Asia.

---

## Business Context

Traditional debt collection relies on human agents at $8–15/hour who:
- Work limited hours (8am–8pm)
- Have inconsistent tone and compliance adherence
- Cannot scale during portfolio stress events
- Struggle with multilingual portfolios

An LLM-powered voice agent solves all four problems simultaneously.

This project demonstrates the **full architecture** of a production AI collections voice agent:
- LangChain conversation flow with stateful memory
- ML-based risk segmentation to personalize conversation strategy
- STT (Speech-to-Text) + TTS (Text-to-Speech) integration via OpenAI Whisper + ElevenLabs
- REST API for inbound/outbound call orchestration
- Compliance guardrails (FDCPA/RBI-aligned)

---

## Architecture

```
Inbound Call / Outbound Dial
         ↓
   [Telephony Layer]
   Twilio / Exotel
         ↓
   [Voice Handler]          ← Whisper STT: speech → text
   voice_handler.py
         ↓
   [Risk Segmentation]      ← ML model: assign borrower strategy (cooperative/firm/escalate)
   risk_segmentation.py
         ↓
   [Conversation Engine]    ← LangChain: stateful dialogue management
   conversation_flow.py
         ↓
   [Response Generator]     ← GPT-4 / Claude with compliance guardrails
   llm_client.py
         ↓
   [TTS Output]             ← ElevenLabs: text → natural voice
         ↓
   [Telephony Layer]        → Borrower hears AI response
         ↓
   [CRM Logger]             → Log outcome: PTP/paid/refused/escalate
   crm_logger.py
```

---

## Results 
| Metric | Before Agent | After Agent |
|---|---|---|
| PTP Conversion Rate | Baseline | +8% |
| Cost per contact | $4.50 (human) | $0.12 (AI) |
| Coverage (calls/day) | 500 | 5,000+ |
| Languages | 2 | 3 (EN/ID/TH) |
| Compliance adherence | 91% | 99.7% |
| Q1 Recovery Impact | — | $2M |

---

## Project Structure

```
llm-collections-agent/
├── src/
│   ├── conversation_flow.py     # LangChain stateful dialogue manager
│   ├── risk_segmentation.py     # ML borrower risk scorer → conversation strategy
│   ├── voice_handler.py         # STT (Whisper) + TTS (ElevenLabs) integration
│   ├── llm_client.py            # LLM abstraction (OpenAI/Anthropic/local)
│   ├── compliance_guard.py      # FDCPA/RBI guardrails
│   └── crm_logger.py            # Outcome logging (PTP, paid, refused, escalate)
├── api/
│   └── main.py                  # FastAPI — Twilio webhook + REST endpoints
├── prompts/
│   ├── system_prompt.txt        # Base agent persona + compliance rules
│   ├── cooperative_strategy.txt # Prompt variant for low-risk, willing borrowers
│   ├── firm_strategy.txt        # Prompt variant for medium-risk borrowers
│   └── escalation_strategy.txt  # Prompt variant for high-risk, unresponsive
├── config/
│   └── settings.py              # Environment config (API keys, thresholds)
├── tests/
│   ├── test_conversation.py
│   └── test_compliance.py
├── app.py                       # Standalone demo (no telephony required)
├── requirements.txt
└── .env.example
```

---

## Quick Start (Demo Mode — no phone required)

```bash
git clone https://github.com/anil10iitr/llm-collections-agent
cd llm-collections-agent
pip install -r requirements.txt
cp .env.example .env   # Add your OpenAI key

# Run text-based conversation demo
python app.py --demo

# Launch full API (Twilio webhook ready)
uvicorn api.main:app --reload --port 8000
```

---

## Compliance Built-In

Every response passes through `compliance_guard.py` which:
- Blocks forbidden phrases ("we will take legal action", threats, harassment)
- Enforces required disclosures at call start (Mini Miranda equivalent)
- Caps contact attempts per borrower per day/week
- Logs all interactions for audit trail

---

## About the Author

**Anil Jhanwar** designed and deployed this system in production at a large fitech achieving $4M business impact. Available for consulting engagements in AI collections, credit risk, and GenAI system design.

📧 jhanwar.anil@gmail.com | 🔗 [linkedin.com/in/aniljhanwar](https://linkedin.com/in/aniljhanwar)
