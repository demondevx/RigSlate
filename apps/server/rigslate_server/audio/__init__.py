"""Local CPU voiceover synthesis engine powered by Kokoro-82M ONNX."""

from __future__ import annotations

from rigslate_server.audio.kokoro_tts import (
    KOKORO_MAX_PHONEME_TOKENS,
    KOKORO_SAMPLE_RATE,
    KOKORO_VOCAB,
    KOKORO_VOICES,
    VoiceoverResult,
    VoiceProfile,
    get_voice_profile,
    load_safetensors_voice_tensor,
    phonemes_to_token_ids,
    resolve_kokoro_model_path,
    resolve_voice_path,
    synthesize_voiceover,
    text_to_kokoro_phonemes,
)

__all__ = [
    "KOKORO_MAX_PHONEME_TOKENS",
    "KOKORO_SAMPLE_RATE",
    "KOKORO_VOCAB",
    "KOKORO_VOICES",
    "VoiceProfile",
    "VoiceoverResult",
    "get_voice_profile",
    "load_safetensors_voice_tensor",
    "phonemes_to_token_ids",
    "resolve_kokoro_model_path",
    "resolve_voice_path",
    "synthesize_voiceover",
    "text_to_kokoro_phonemes",
]
