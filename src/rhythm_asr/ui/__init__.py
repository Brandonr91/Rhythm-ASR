"""Canonical re-export facade for `rhythm_asr.ui` (8/8 symbols)."""

from __future__ import annotations

from rhythm_asr.ui.dialogs import (
    CatchMeUpDialog,
    PairApprovalDialog,
    SaveTranscriptDialog,
    _RecapSignals,
)
from rhythm_asr.ui.analyzer_dialog import (
    TranscriptAnalyzerDialog,
    _AnalyzerSignals,
)
from rhythm_asr.ui.settings_window import (
    SettingsWindow,
    _DOT_COLORS,
)

__all__ = [
    "CatchMeUpDialog",
    "PairApprovalDialog",
    "SaveTranscriptDialog",
    "SettingsWindow",
    "TranscriptAnalyzerDialog",
    "_AnalyzerSignals",
    "_DOT_COLORS",
    "_RecapSignals",
]
