"""Pashmak Persian TTS Production API package."""

from nimruz_tts.api.app import create_app
from nimruz_tts.api.config import APISettings

__all__ = ["APISettings", "create_app"]
