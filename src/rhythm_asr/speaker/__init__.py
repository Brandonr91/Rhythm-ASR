"""Canonical re-export facade for `rhythm_asr.speaker` (29/29 symbols)."""

from __future__ import annotations

from rhythm_asr.speaker.audio_features import (
    CAMPPLUS_MODEL,
    COHORTS_DIR,
    DEFAULT_SEG_MODEL,
    DEFAULT_SPEAKER_MODEL,
    DEFAULT_VAD_MODEL,
    REDIMNET2_B6_MODEL,
    REDIMNET2_B6_WIN,
    REDIMNET2_PLUS_MODEL,
    RESNET293_MODEL,
    ROOT_DIR,
    SAMPLE_RATE,
    SPEAKER_MODEL_VERSIONS,
    SPEAKER_PALETTE,
    VOICEPRINTS_FILE,
    _MEL_FBANK,
    _POVEY_WIN,
    _build_kaldi_mel_matrix,
    _highpass_boom,
    _hz_to_mel,
    _mel_to_hz,
    canonical_speaker_model_version,
    kaldi_fbank_80,
    preprocess_speaker_waveform,
    speaker_color,
)
from rhythm_asr.speaker.vad import (
    SileroStreamVad,
)
from rhythm_asr.speaker.segmenter import (
    PyannoteSegmenter,
)
from rhythm_asr.speaker.diarizer import (
    SpeakerDiarizer,
    SpeakerProfile,
    logger,
)

__all__ = [
    "CAMPPLUS_MODEL",
    "COHORTS_DIR",
    "DEFAULT_SEG_MODEL",
    "DEFAULT_SPEAKER_MODEL",
    "DEFAULT_VAD_MODEL",
    "PyannoteSegmenter",
    "REDIMNET2_B6_MODEL",
    "REDIMNET2_B6_WIN",
    "REDIMNET2_PLUS_MODEL",
    "RESNET293_MODEL",
    "ROOT_DIR",
    "SAMPLE_RATE",
    "SPEAKER_MODEL_VERSIONS",
    "SPEAKER_PALETTE",
    "SileroStreamVad",
    "SpeakerDiarizer",
    "SpeakerProfile",
    "VOICEPRINTS_FILE",
    "_MEL_FBANK",
    "_POVEY_WIN",
    "_build_kaldi_mel_matrix",
    "_highpass_boom",
    "_hz_to_mel",
    "_mel_to_hz",
    "canonical_speaker_model_version",
    "kaldi_fbank_80",
    "logger",
    "preprocess_speaker_waveform",
    "speaker_color",
]
