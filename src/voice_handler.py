"""
Voice Handler — STT + TTS Integration
=======================================
Speech-to-Text:  OpenAI Whisper API
Text-to-Speech:  ElevenLabs (natural, low-latency voice)

In production (Grab deployment):
  - STT: Google Cloud Speech-to-Text (lower latency in SEA)
  - TTS: Azure Cognitive Services (multilingual: EN/ID/TH)
  - Telephony: Twilio (US/EU) or Exotel (India/SEA)
"""

import os
import io
import logging
import tempfile
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")

# ElevenLabs voice IDs (professional, neutral tone — suitable for collections)
VOICE_IDS = {
    "en": "EXAVITQu4vr4xnSDxMaL",   # Sarah — clear, professional
    "id": "pNInz6obpgDQGcFmaJgB",   # Indonesian-accented voice
    "th": "yoZ06aMxZJJ28mfd3POQ",   # Thai-accented voice
}


class SpeechToText:
    """
    Transcribe audio bytes to text using OpenAI Whisper.
    Supports multilingual transcription automatically.
    """

    def __init__(self, model: str = "whisper-1"):
        self.model = model

    def transcribe(self, audio_bytes: bytes, language: Optional[str] = None) -> str:
        """
        Transcribe audio bytes to text.

        Parameters
        ----------
        audio_bytes : bytes
            Raw audio (WAV, MP3, OGG, FLAC — Whisper handles all)
        language : str, optional
            ISO 639-1 code ("en", "id", "th"). If None, auto-detected.

        Returns
        -------
        str : Transcribed text
        """
        try:
            from openai import OpenAI
            client = OpenAI(api_key=OPENAI_API_KEY)

            # Write to temp file (Whisper API requires file-like object)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            with open(tmp_path, "rb") as audio_file:
                kwargs = {"model": self.model, "file": audio_file}
                if language:
                    kwargs["language"] = language
                result = client.audio.transcriptions.create(**kwargs)

            os.unlink(tmp_path)
            transcript = result.text.strip()
            logger.info(f"  STT transcript: '{transcript[:80]}'")
            return transcript

        except Exception as e:
            logger.error(f"STT error: {e}")
            return ""

    def transcribe_mock(self, audio_bytes: bytes) -> str:
        """Mock transcription for testing without API keys."""
        logger.warning("Using mock STT — for testing only")
        return "I understand, let me check my schedule for next week."


class TextToSpeech:
    """
    Convert text to natural speech using ElevenLabs API.
    Falls back to gTTS (free, lower quality) if ElevenLabs unavailable.
    """

    def __init__(self, language: str = "en"):
        self.language = language
        self.voice_id = VOICE_IDS.get(language, VOICE_IDS["en"])

    def synthesize(self, text: str) -> bytes:
        """
        Convert text to audio bytes (MP3).

        Returns
        -------
        bytes : MP3 audio data, ready to stream to caller
        """
        if ELEVENLABS_API_KEY:
            return self._elevenlabs_synthesize(text)
        else:
            logger.warning("ElevenLabs key not set — falling back to gTTS")
            return self._gtts_synthesize(text)

    def _elevenlabs_synthesize(self, text: str) -> bytes:
        """High-quality TTS via ElevenLabs."""
        import requests
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}"
        headers = {
            "xi-api-key": ELEVENLABS_API_KEY,
            "Content-Type": "application/json",
        }
        payload = {
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": 0.65,         # More stable = consistent tone (good for compliance)
                "similarity_boost": 0.75,
                "style": 0.25,
                "use_speaker_boost": True,
            },
        }
        response = requests.post(url, json=payload, headers=headers)
        response.raise_for_status()
        logger.info(f"  TTS synthesized {len(text)} chars → {len(response.content)} bytes audio")
        return response.content

    def _gtts_synthesize(self, text: str) -> bytes:
        """Free fallback TTS using gTTS."""
        from gtts import gTTS
        tts = gTTS(text=text, lang=self.language, slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()

    def save_to_file(self, text: str, output_path: str):
        """Save synthesized audio to file."""
        audio = self.synthesize(text)
        with open(output_path, "wb") as f:
            f.write(audio)
        logger.info(f"  Audio saved → {output_path}")


class VoiceHandler:
    """
    Unified voice I/O handler for one call session.
    Manages the STT → process → TTS loop.
    """

    def __init__(self, language: str = "en"):
        self.stt = SpeechToText()
        self.tts = TextToSpeech(language=language)
        self.language = language

    def process_audio_turn(
        self,
        audio_bytes: bytes,
        conversation_engine,
    ) -> Tuple[str, bytes]:
        """
        Full turn: audio in → text → LLM response → audio out.

        Returns
        -------
        (borrower_text, response_audio_bytes)
        """
        # 1. Transcribe borrower speech
        borrower_text = self.stt.transcribe(audio_bytes, language=self.language)

        if not borrower_text.strip():
            silence_response = "I'm sorry, I didn't catch that. Could you please repeat?"
            return "", self.tts.synthesize(silence_response)

        # 2. Get LLM response
        agent_text = conversation_engine.respond(borrower_text)

        # 3. Synthesize agent speech
        audio_response = self.tts.synthesize(agent_text)

        return borrower_text, audio_response
