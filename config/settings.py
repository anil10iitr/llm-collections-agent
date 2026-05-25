"""config/settings.py — Environment configuration"""
import os
from dataclasses import dataclass


@dataclass
class Settings:
    openai_api_key:     str  = os.getenv("OPENAI_API_KEY", "")
    elevenlabs_api_key: str  = os.getenv("ELEVENLABS_API_KEY", "")
    twilio_account_sid: str  = os.getenv("TWILIO_ACCOUNT_SID", "")
    twilio_auth_token:  str  = os.getenv("TWILIO_AUTH_TOKEN", "")
    twilio_phone_number:str  = os.getenv("TWILIO_PHONE_NUMBER", "")

    llm_model:          str  = "gpt-4o"
    llm_temperature:    float = 0.3
    max_turns_per_call: int  = 30

    risk_model_path:    str  = "outputs/models/risk_segmentor.pkl"
    call_log_dir:       str  = "outputs/call_logs"


settings = Settings()
