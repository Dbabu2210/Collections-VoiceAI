"""Explicit provider composition; adding a provider does not touch call logic."""

import asyncio
from dataclasses import dataclass
from typing import Optional

from sarvamai import AsyncSarvamAI

from voice_agent.config import Settings
from voice_agent.providers.sarvam import (
    SarvamLanguageModel,
    SarvamSpeechRecognizer,
    SarvamSpeechSynthesizer,
    SarvamStreamingRecognizer,
    SarvamStreamingSynthesizer,
)
from voice_agent.shared.ports import (
    LanguageModel,
    SpeechRecognizer,
    SpeechSynthesizer,
    StreamingSpeechRecognizer,
    StreamingSpeechSynthesizer,
)


@dataclass(frozen=True)
class Providers:
    """Independent ASR, LLM, and TTS contracts; mixed vendors are supported.

    The streaming entries are present only when the matching transport is
    configured as realtime; the request/response providers always remain usable.
    """

    asr: SpeechRecognizer
    llm: LanguageModel
    tts: SpeechSynthesizer
    streaming_asr: Optional[StreamingSpeechRecognizer] = None
    streaming_tts: Optional[StreamingSpeechSynthesizer] = None


def build_providers(client: AsyncSarvamAI, settings: Settings) -> Providers:
    """Accept worker resources; return configured providers or reject unknown names."""
    for name in (settings.asr_provider, settings.llm_provider, settings.tts_provider):
        if name != "sarvam":
            raise ValueError("Unsupported provider: " + name)
    if not settings.sarvam_api_key.strip():
        raise ValueError("Set SARVAM_API_KEY before starting a Sarvam worker")
    # Separate budgets prevent a slow LLM stream from occupying the TTS slots
    # needed to consume it. There is no nested acquisition of the same semaphore.
    return Providers(
        SarvamSpeechRecognizer(client, settings, asyncio.Semaphore(settings.max_provider_requests)),
        SarvamLanguageModel(client, settings, asyncio.Semaphore(settings.max_provider_requests)),
        SarvamSpeechSynthesizer(
            client, settings, asyncio.Semaphore(settings.max_provider_requests)
        ),
        SarvamStreamingRecognizer(client, settings)
        if settings.asr_transport == "realtime"
        else None,
        SarvamStreamingSynthesizer(client, settings)
        if settings.tts_transport == "realtime"
        else None,
    )
