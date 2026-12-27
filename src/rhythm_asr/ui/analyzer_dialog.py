"""Non-blocking end-of-recording TranscriptAnalyzerDialog (Ollama / LM Studio / $0 stats)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import (
    QObject,
    Qt,
    Signal,
)
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from rhythm_asr.gui_config import save_config
from rhythm_asr.ios_widgets import (
    IOSCard,
    IOSPillToggle,
    make_section_header,
)
from rhythm_asr.transcript_analyzer import (
    ANALYSIS_MODULES,
    AnalysisOptions,
    TranscriptTurn,
    derive_summary_path,
    extract_vocab_suggestions,
    list_backend_models,
    list_recent_transcripts,
    list_transcript_speakers,
    load_transcript_file,
    merge_custom_vocab,
    normalize_summary_modules,
    parse_transcript_lines,
    run_analysis,
    save_summary_markdown,
    validate_analysis_options,
)
from rhythm_asr.ui_theme import build_stylesheet

if TYPE_CHECKING:
    from rhythm_asr.overlay_app import OverlayApp


class _AnalyzerSignals(QObject):
    token_arrived = Signal(str)
    status_text = Signal(str)
    models_loaded = Signal(int, list, str, bool)  # (gen, models, err, manual_trigger)
    run_done = Signal(str, str)   # (markdown, saved_path_str)
    run_error = Signal(str)
    run_cancelled = Signal()


class TranscriptAnalyzerDialog(QDialog):
    """Non-blocking, toggle-able End-of-Recording Transcript Analyzer & LLM Summarizer."""

    def __init__(
        self,
        app_ctrl: "OverlayApp",
        source_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.ctrl = app_ctrl
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowTitle("Rhythm-ASR - Transcript Analyzer")
        self.setMinimumSize(460, 680)
        self.resize(520, 840)

        self._syncing = False
        self._running = False
        self._closed = False
        self._models_req_gen = 0
        self._cancel_evt = threading.Event()
        self._turns: list[TranscriptTurn] = []
        self._source_path: Path | None = source_path
        self._is_external_file: bool = False
        self._source_label: str = "Active Session"
        self._raw_markdown: str = ""
        self._stream_buf: list[str] = []

        self._sig = _AnalyzerSignals(self)
        self._sig.token_arrived.connect(self._on_token)
        self._sig.status_text.connect(self._set_status)
        self._sig.models_loaded.connect(self._on_models_loaded)
        self._sig.run_done.connect(self._on_run_done)
        self._sig.run_error.connect(self._on_run_error)
        self._sig.run_cancelled.connect(self._on_run_cancelled)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        # Header + Source bar (Stitch compact 2-line header)
        hdr_col = QVBoxLayout()
        hdr_col.setContentsMargins(0, 0, 0, 0)
        hdr_col.setSpacing(3)
        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(8)
        title = QLabel("Transcript Analyzer")
        title.setObjectName("iosStatusTitle")
        self.btn_use_active = QPushButton("Active")
        self.btn_use_active.setObjectName("iosStatusBadge")
        self.btn_use_active.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_use_active.setToolTip("Reload active session transcript")
        self.btn_use_active.clicked.connect(lambda: self.reload_active_session(force=True))
        self.recent_combo = QComboBox()
        self.recent_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.recent_combo.setMinimumContentsLength(8)
        self.recent_combo.setMinimumWidth(104)
        self.recent_combo.setMaximumWidth(155)
        self.recent_combo.setToolTip("Open a recently saved transcript (✓ = summary already exists)")
        self.recent_combo.activated.connect(self._on_recent_selected)
        self.btn_load_file = QPushButton("Load .txt...")
        self.btn_load_file.setObjectName("compactPillBtn")
        self.btn_load_file.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_load_file.clicked.connect(self._load_external_file)
        hdr_row.addWidget(title)
        hdr_row.addWidget(self.btn_use_active)
        hdr_row.addStretch(1)
        hdr_row.addWidget(self.recent_combo)
        hdr_row.addWidget(self.btn_load_file)
        hdr_col.addLayout(hdr_row)

        self.src_lbl = QLabel("Active Session · 0 turns · 0 words")
        self.src_lbl.setObjectName("iosMonoMuted")
        hdr_col.addWidget(self.src_lbl)
        root.addLayout(hdr_col)

        # Scope Card (Time Range + Speaker Focus matching Stitch)
        scope_card = IOSCard()
        sc_w = QWidget()
        sc_lay = QVBoxLayout(sc_w)
        sc_lay.setContentsMargins(0, 0, 0, 0)
        sc_lay.setSpacing(6)

        time_top = QHBoxLayout()
        time_top.setContentsMargins(0, 0, 0, 0)
        time_top.setSpacing(6)
        self.time_range_btn = IOSPillToggle("Time Range", tint=True)
        self.time_range_btn.setToolTip("Limit analysis to a specific [Start -> End] timestamp window")
        self.time_range_btn.toggled.connect(self._on_scope_toggled)
        self.time_span_lbl = QLabel("--:--:-- → --:--:--")
        self.time_span_lbl.setObjectName("iosMonoMuted")
        time_top.addWidget(self.time_range_btn)
        time_top.addStretch(1)
        time_top.addWidget(self.time_span_lbl)
        sc_lay.addLayout(time_top)

        time_row = QHBoxLayout()
        time_row.setContentsMargins(0, 0, 0, 0)
        time_row.setSpacing(6)
        self.start_ts_combo = QComboBox()
        self.start_ts_combo.setMinimumWidth(120)
        self.start_ts_combo.currentIndexChanged.connect(self._update_time_span_label)
        self.end_ts_combo = QComboBox()
        self.end_ts_combo.setMinimumWidth(120)
        self.end_ts_combo.currentIndexChanged.connect(self._update_time_span_label)
        time_row.addWidget(self.start_ts_combo, 1)
        time_row.addWidget(self.end_ts_combo, 1)
        sc_lay.addLayout(time_row)

        sp_row = QHBoxLayout()
        sp_row.setContentsMargins(0, 2, 0, 0)
        sp_row.setSpacing(6)
        sp_col = QVBoxLayout()
        sp_col.setContentsMargins(0, 0, 0, 0)
        sp_col.setSpacing(2)
        sp_lbl = QLabel("Speaker Focus")
        sp_lbl.setObjectName("iosRowSub")
        self.speaker_focus_combo = QComboBox()
        self.speaker_focus_combo.currentIndexChanged.connect(self._on_scope_toggled)
        sp_col.addWidget(sp_lbl)
        sp_col.addWidget(self.speaker_focus_combo)
        self.isolate_sp_btn = IOSPillToggle("Isolate Speaker Lines", tint=True)
        self.isolate_sp_btn.setToolTip(
            "When ON, strips all other speakers' lines; when OFF, keeps full context while centering analysis on this speaker"
        )
        sp_row.addLayout(sp_col, 1)
        sp_row.addWidget(self.isolate_sp_btn, 0, Qt.AlignmentFlag.AlignBottom)
        sc_lay.addLayout(sp_row)
        scope_card.add_widget_row(sc_w, pad_x=12, pad_y=10)
        root.addWidget(scope_card)

        # A-la-Carte Modules Card (100% toggle-able)
        mod_hdr = QHBoxLayout()
        mod_hdr.setContentsMargins(2, 2, 2, 0)
        mod_hdr.setSpacing(6)
        mh_lbl = make_section_header("Modules (Toggle Any)")
        mh_lbl.setContentsMargins(0, 0, 0, 0)
        mod_hdr.addWidget(mh_lbl)
        mod_hdr.addStretch(1)
        btn_all = QPushButton("All")
        btn_all.setObjectName("compactPillBtn")
        btn_all.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_all.clicked.connect(lambda: self._set_all_modules(True))
        btn_none = QPushButton("None")
        btn_none.setObjectName("compactPillBtn")
        btn_none.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_none.clicked.connect(lambda: self._set_all_modules(False))
        mod_hdr.addWidget(btn_all)
        mod_hdr.addWidget(btn_none)
        root.addLayout(mod_hdr)

        mod_card = IOSCard()
        mod_w = QWidget()
        mod_lay = QVBoxLayout(mod_w)
        mod_lay.setContentsMargins(0, 0, 0, 0)
        mod_lay.setSpacing(6)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        self._module_btns: dict[str, IOSPillToggle] = {}
        saved_mods = normalize_summary_modules(self.ctrl.cfg.summary_modules)
        for idx, spec in enumerate(ANALYSIS_MODULES):
            btn = IOSPillToggle(spec.label.replace("&", "&&"), tint=True)
            btn.setToolTip(spec.description)
            btn.setChecked(saved_mods.get(spec.key, spec.default_enabled))
            btn.toggled.connect(self._save_preferences)
            self._module_btns[spec.key] = btn
            grid.addWidget(btn, idx // 2, idx % 2)
        mod_lay.addLayout(grid)

        cp_col = QVBoxLayout()
        cp_col.setContentsMargins(0, 2, 0, 0)
        cp_col.setSpacing(4)
        cp_top = QHBoxLayout()
        cp_top.setContentsMargins(0, 0, 0, 0)
        self.custom_prompt_btn = IOSPillToggle("Custom Prompt", tint=True)
        self.custom_prompt_btn.toggled.connect(self._on_scope_toggled)
        cp_top.addWidget(self.custom_prompt_btn)
        cp_top.addStretch(1)
        self.custom_prompt_edit = QLineEdit()
        self.custom_prompt_edit.setPlaceholderText("e.g. Summarize what Host argued about 2028")
        self.custom_prompt_edit.setEnabled(False)
        cp_col.addLayout(cp_top)
        cp_col.addWidget(self.custom_prompt_edit)
        mod_lay.addLayout(cp_col)
        mod_card.add_widget_row(mod_w, pad_x=12, pad_y=10)
        root.addWidget(mod_card)

        # Engine & Options Card (2x2 Stitch pill grid)
        eng_card = IOSCard()
        eng_w = QWidget()
        eng_lay = QVBoxLayout(eng_w)
        eng_lay.setContentsMargins(0, 0, 0, 0)
        eng_lay.setSpacing(6)

        prov_row = QHBoxLayout()
        prov_row.setContentsMargins(0, 0, 0, 0)
        prov_row.setSpacing(6)
        self.provider_combo = QComboBox()
        self.provider_combo.addItem("Ollama (Local)", "ollama")
        self.provider_combo.addItem("LM Studio (Local)", "lmstudio")
        self.provider_combo.addItem("Custom OpenAI", "openai_compat")
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setMinimumWidth(140)
        self.model_combo.activated.connect(self._save_preferences)
        if self.model_combo.lineEdit() is not None:
            self.model_combo.lineEdit().editingFinished.connect(self._save_preferences)

        self.btn_refresh_models = QPushButton("Models")
        self.btn_refresh_models.setObjectName("compactPillBtn")
        self.btn_refresh_models.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_models.setToolTip("Query local/custom server for available model names")
        self.btn_refresh_models.clicked.connect(lambda: self._refresh_models_async(manual=True))

        prov_row.addWidget(self.provider_combo)
        prov_row.addWidget(self.model_combo, 1)
        prov_row.addWidget(self.btn_refresh_models)
        eng_lay.addLayout(prov_row)

        self.custom_ep_row = QWidget()
        cep_lay = QHBoxLayout(self.custom_ep_row)
        cep_lay.setContentsMargins(0, 0, 0, 0)
        cep_lay.setSpacing(6)
        self.base_url_edit = QLineEdit()
        self.base_url_edit.setPlaceholderText("Base URL (e.g. https://api.openai.com/v1)")
        self.base_url_edit.editingFinished.connect(self._save_preferences)
        self.api_env_edit = QLineEdit()
        self.api_env_edit.setPlaceholderText("API Key Env Var (e.g. OPENAI_API_KEY)")
        self.api_env_edit.setToolTip("Environment variable name holding your API key (raw keys are never stored)")
        self.api_env_edit.editingFinished.connect(self._save_preferences)
        cep_lay.addWidget(self.base_url_edit, 2)
        cep_lay.addWidget(self.api_env_edit, 1)
        eng_lay.addWidget(self.custom_ep_row)

        opt_grid = QGridLayout()
        opt_grid.setContentsMargins(0, 2, 0, 0)
        opt_grid.setHorizontalSpacing(6)
        opt_grid.setVerticalSpacing(6)
        self.fast_think_btn = IOSPillToggle("Fast (No Think)", tint=True)
        self.fast_think_btn.setToolTip("Disable hidden reasoning tokens in Ollama/Qwen3.5 for much faster output")
        self.fast_think_btn.toggled.connect(self._save_preferences)
        self.unload_gpu_btn = IOSPillToggle("Unload ASR GPU", tint=True)
        self.unload_gpu_btn.setToolTip("Release Parakeet/Cohere/ReDimNet2 VRAM before local LLM inference")
        self.unload_gpu_btn.toggled.connect(self._save_preferences)
        self.auto_save_md_btn = IOSPillToggle("Auto-save .summary.md", tint=True)
        self.auto_save_md_btn.setToolTip("Automatically save output next to the active/loaded transcript file")
        self.auto_save_md_btn.toggled.connect(self._save_preferences)
        self.render_md_btn = IOSPillToggle("Rendered MD", tint=True)
        self.render_md_btn.setChecked(True)
        self.render_md_btn.toggled.connect(self._refresh_output_view)
        opt_grid.addWidget(self.fast_think_btn, 0, 0)
        opt_grid.addWidget(self.unload_gpu_btn, 0, 1)
        opt_grid.addWidget(self.auto_save_md_btn, 1, 0)
        opt_grid.addWidget(self.render_md_btn, 1, 1)
        eng_lay.addLayout(opt_grid)
        eng_card.add_widget_row(eng_w, pad_x=12, pad_y=10)
        root.addWidget(eng_card)

        # Run / Cancel + Status bar
        act_row = QHBoxLayout()
        act_row.setSpacing(6)
        self.btn_run = QPushButton("Generate Analysis")
        self.btn_run.setObjectName("compactPrimaryBtn")
        self.btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run.clicked.connect(self._start_analysis)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setObjectName("compactPillBtn")
        self.btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_analysis)
        self.status_lbl = QLabel("Ready")
        self.status_lbl.setObjectName("iosMonoMuted")
        self.status_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        act_row.addWidget(self.btn_run)
        act_row.addWidget(self.btn_cancel)
        act_row.addWidget(self.status_lbl, 1)
        root.addLayout(act_row)

        # Output Markdown Viewer
        self.output_view = QTextEdit()
        self.output_view.setObjectName("logView")
        self.output_view.setReadOnly(True)
        self.output_view.setPlaceholderText("Generated summary, chapter breakdown, speaker analysis, agreements, and disagreements will stream here...")
        root.addWidget(self.output_view, 1)

        # Contextual utility row (+ Vocab Hints / Resume Captions) - collapses cleanly when hidden
        self._extra_bot_row = QWidget()
        extra_lay = QHBoxLayout(self._extra_bot_row)
        extra_lay.setContentsMargins(0, 0, 0, 0)
        extra_lay.setSpacing(6)
        self.btn_add_vocab = QPushButton("+ Vocab Hints")
        self.btn_add_vocab.setObjectName("tintActionBtn")
        self.btn_add_vocab.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add_vocab.setToolTip("Append suggested 'heard => Replacement' rules from this analysis into Custom Vocab")
        self.btn_add_vocab.setVisible(False)
        self.btn_add_vocab.clicked.connect(self._apply_vocab_hints)
        self.btn_resume_captions = QPushButton("Resume Captions")
        self.btn_resume_captions.setObjectName("tintActionBtn")
        self.btn_resume_captions.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_resume_captions.setToolTip("Reload GPU models and resume live captions")
        self.btn_resume_captions.setVisible(False)
        self.btn_resume_captions.clicked.connect(self._resume_captions)
        extra_lay.addWidget(self.btn_add_vocab)
        extra_lay.addStretch(1)
        extra_lay.addWidget(self.btn_resume_captions)
        self._extra_bot_row.setVisible(False)
        root.addWidget(self._extra_bot_row)

        # Bottom Copy / Save / Close row (3 buttons - fits 520 px at 100% and 125% DPI)
        bot_row = QHBoxLayout()
        bot_row.setSpacing(6)
        self.btn_copy_md = QPushButton("Copy Markdown")
        self.btn_copy_md.setObjectName("compactPrimaryBtn")
        self.btn_copy_md.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy_md.clicked.connect(self._copy_markdown)
        self.btn_save_md = QPushButton("Save .md As...")
        self.btn_save_md.setObjectName("compactPillBtn")
        self.btn_save_md.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save_md.clicked.connect(self._save_markdown_as)
        btn_close = QPushButton("Close")
        btn_close.setObjectName("compactPillBtn")
        btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_close.clicked.connect(self.close)
        bot_row.addWidget(self.btn_copy_md)
        bot_row.addWidget(self.btn_save_md)
        bot_row.addStretch(1)
        bot_row.addWidget(btn_close)
        root.addLayout(bot_row)

        self._load_preferences()
        self.reload_active_session(fallback_path=source_path, force=True)
        self._refresh_recent_transcripts()
        self.refresh_resume_state()
        self._refresh_models_async(manual=False)

    def apply_theme(self, theme_name: str) -> None:
        self.setStyleSheet(build_stylesheet(theme_name))

    def _load_preferences(self) -> None:
        cfg = self.ctrl.cfg
        self._syncing = True
        try:
            idx = self.provider_combo.findData(cfg.summary_provider)
            self.provider_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.model_combo.setCurrentText(cfg.summary_model or "qwen3.5:9b")
            self.base_url_edit.setText(cfg.summary_base_url)
            self.api_env_edit.setText(cfg.summary_api_key_env)
            self.fast_think_btn.setChecked(bool(cfg.summary_fast_no_think))
            self.unload_gpu_btn.setChecked(bool(cfg.summary_unload_asr_gpu))
            self.auto_save_md_btn.setChecked(bool(cfg.summary_auto_save_md))
            mods = normalize_summary_modules(cfg.summary_modules)
            for k, btn in self._module_btns.items():
                btn.setChecked(mods.get(k, False))
        finally:
            self._syncing = False
        self._update_provider_visibility()
        self._on_scope_toggled()

    def _save_preferences(self, *_args) -> None:
        if self._syncing:
            return
        cfg = self.ctrl.cfg
        cfg.summary_provider = str(self.provider_combo.currentData() or "ollama")
        cfg.summary_model = self.model_combo.currentText().strip() or "qwen3.5:9b"
        cfg.summary_base_url = self.base_url_edit.text().strip()
        cfg.summary_api_key_env = self.api_env_edit.text().strip()
        cfg.summary_fast_no_think = self.fast_think_btn.isChecked()
        cfg.summary_unload_asr_gpu = self.unload_gpu_btn.isChecked()
        cfg.summary_auto_save_md = self.auto_save_md_btn.isChecked()
        cfg.summary_modules = {k: btn.isChecked() for k, btn in self._module_btns.items()}
        save_config(cfg)

    def _set_all_modules(self, state: bool) -> None:
        self._syncing = True
        try:
            for btn in self._module_btns.values():
                btn.setChecked(bool(state))
        finally:
            self._syncing = False
        self._save_preferences()

    def _update_provider_visibility(self) -> None:
        prov = str(self.provider_combo.currentData() or "ollama")
        self.custom_ep_row.setVisible(prov == "openai_compat")
        self.fast_think_btn.setVisible(prov == "ollama")
        self.unload_gpu_btn.setVisible(prov in ("ollama", "lmstudio"))

    def _on_provider_changed(self) -> None:
        self._update_provider_visibility()
        self._save_preferences()
        if not self._syncing:
            self._refresh_models_async()

    def _on_scope_toggled(self, *_args) -> None:
        tr_on = self.time_range_btn.isChecked() and bool(self._turns)
        self.start_ts_combo.setEnabled(tr_on)
        self.end_ts_combo.setEnabled(tr_on)
        sp_sel = str(self.speaker_focus_combo.currentData() or "")
        self.isolate_sp_btn.setEnabled(bool(sp_sel))
        if not sp_sel and self.isolate_sp_btn.isChecked():
            self.isolate_sp_btn.setChecked(False)
        self.custom_prompt_edit.setEnabled(self.custom_prompt_btn.isChecked())

    def reload_active_session(self, fallback_path: Path | None = None, force: bool = False) -> None:
        if self._running:
            return
        if not force and self._is_external_file:
            return
        lines = list(self.ctrl.transcript.entries)
        if self.ctrl.cfg.transcript_logging_enabled and self.ctrl.transcript._cur_words:
            pending_sp = f"{self.ctrl.transcript._cur_speaker}: " if self.ctrl.transcript._cur_speaker else ""
            pending_ts = self.ctrl.transcript._cur_stamp or "00:00:00"
            lines.append(f"[{pending_ts}] {pending_sp}{' '.join(self.ctrl.transcript._cur_words)}")
        resolved_path = (
            self.ctrl.transcript.session_file
            or fallback_path
            or getattr(self.ctrl, "last_saved_transcript_path", None)
        )
        self._source_path = resolved_path
        self._is_external_file = False
        self._source_label = (
            f"Active Session ({self._source_path.name})"
            if self._source_path is not None
            else "Active Session"
        )
        if hasattr(self, "recent_combo"):
            self.recent_combo.blockSignals(True)
            self.recent_combo.setCurrentIndex(0)
            self.recent_combo.blockSignals(False)
        self._populate_turns(parse_transcript_lines(lines))

    def _load_external_file(self) -> None:
        if self._running:
            return
        start_dir = str(self.ctrl.transcript.target_dir(self.ctrl.cfg))
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Open Saved Transcript",
            start_dir,
            "Transcript Files (*.txt *.md *.log);;All Files (*.*)",
        )
        if not chosen:
            return
        p = Path(chosen)
        try:
            turns = load_transcript_file(p)
        except Exception as exc:
            self._set_status(f"Could not read file: {exc}")
            return
        self._source_path = p
        self._is_external_file = True
        self._source_label = p.name
        if hasattr(self, "recent_combo"):
            self.recent_combo.blockSignals(True)
            self.recent_combo.setCurrentIndex(0)
            self.recent_combo.blockSignals(False)
        self._populate_turns(turns)

    def _update_time_span_label(self) -> None:
        if not self._turns:
            self.time_span_lbl.setText("--:--:-- → --:--:--")
            return
        i0 = int(self.start_ts_combo.currentData()) if self.start_ts_combo.count() > 0 else 0
        i1 = int(self.end_ts_combo.currentData()) if self.end_ts_combo.count() > 0 else len(self._turns) - 1
        lo, hi = (i0, i1) if i0 <= i1 else (i1, i0)
        ts0 = self._turns[max(0, min(lo, len(self._turns) - 1))].stamp or "--:--:--"
        ts1 = self._turns[max(0, min(hi, len(self._turns) - 1))].stamp or "--:--:--"
        self.time_span_lbl.setText(f"{ts0} → {ts1}")

    def _populate_turns(self, turns: list[TranscriptTurn]) -> None:
        self._turns = turns
        total_words = sum(t.word_count for t in turns)
        self.src_lbl.setText(f"{self._source_label} · {len(turns)} turns · {total_words:,} words")

        self.start_ts_combo.blockSignals(True)
        self.end_ts_combo.blockSignals(True)
        self.speaker_focus_combo.blockSignals(True)
        try:
            self.start_ts_combo.clear()
            self.end_ts_combo.clear()
            for t in turns:
                preview = t.text[:18] + ("..." if len(t.text) > 18 else "")
                lbl = f"[{t.stamp or '--:--:--'}] {t.speaker}: {preview}"
                self.start_ts_combo.addItem(lbl, t.index)
                self.end_ts_combo.addItem(lbl, t.index)
            if turns:
                self.start_ts_combo.setCurrentIndex(0)
                self.end_ts_combo.setCurrentIndex(len(turns) - 1)

            prev_sp = str(self.speaker_focus_combo.currentData() or "")
            self.speaker_focus_combo.clear()
            self.speaker_focus_combo.addItem("All Speakers", "")
            for sp in list_transcript_speakers(turns):
                self.speaker_focus_combo.addItem(sp, sp)
            idx_sp = self.speaker_focus_combo.findData(prev_sp)
            if idx_sp >= 0:
                self.speaker_focus_combo.setCurrentIndex(idx_sp)
        finally:
            self.start_ts_combo.blockSignals(False)
            self.end_ts_combo.blockSignals(False)
            self.speaker_focus_combo.blockSignals(False)
        self._update_time_span_label()
        self._on_scope_toggled()

    def _emit_safe(self, sig, *args) -> None:
        if self._closed:
            return
        try:
            sig.emit(*args)
        except RuntimeError:
            pass

    def _refresh_models_async(self, manual: bool = False) -> None:
        prov = str(self.provider_combo.currentData() or "ollama")
        base_url = self.base_url_edit.text().strip() if prov == "openai_compat" else ""
        api_env = self.api_env_edit.text().strip() if prov == "openai_compat" else ""
        self._models_req_gen += 1
        req_gen = self._models_req_gen
        if manual:
            self._set_status(f"Checking {prov} models...")

        def _worker() -> None:
            try:
                models = list_backend_models(prov, base_url=base_url, api_key_env=api_env, timeout=3.0)
                self._emit_safe(self._sig.models_loaded, req_gen, models, "", manual)
            except Exception as exc:
                self._emit_safe(self._sig.models_loaded, req_gen, [], str(exc), manual)

        threading.Thread(target=_worker, daemon=True, name="parakeet-analyzer-models").start()

    def _on_models_loaded(self, req_gen: int, models: list, err: str, manual: bool) -> None:
        if req_gen != self._models_req_gen:
            return
        if err:
            if manual:
                self._set_status(f"Could not list models: {err}")
            return
        if not models:
            if manual:
                self._set_status("Server responded with 0 models.")
            return
        cur = self.model_combo.currentText().strip()
        self._syncing = True
        try:
            self.model_combo.clear()
            for m in models:
                self.model_combo.addItem(str(m))
            if cur:
                idx = self.model_combo.findText(cur)
                if idx >= 0:
                    self.model_combo.setCurrentIndex(idx)
                else:
                    self.model_combo.setCurrentText(cur)
        finally:
            self._syncing = False
        if manual:
            self._set_status(f"Found {len(models)} model(s).")

    def _set_status(self, text: str) -> None:
        self.status_lbl.setText(text)

    def _refresh_recent_transcripts(self) -> None:
        folder = self.ctrl.transcript.target_dir(self.ctrl.cfg)
        items = list_recent_transcripts(folder, limit=10)
        self.recent_combo.blockSignals(True)
        try:
            self.recent_combo.clear()
            self.recent_combo.addItem("Recent...", "")
            for p, has_sum in items:
                prefix = "✓ " if has_sum else ""
                short = p.name if len(p.name) <= 26 else f"{p.name[:23]}..."
                self.recent_combo.addItem(f"{prefix}{short}", str(p))
            self.recent_combo.setCurrentIndex(0)
            self.recent_combo.setEnabled(bool(items) and not self._running)
        finally:
            self.recent_combo.blockSignals(False)

    def _on_recent_selected(self, idx: int) -> None:
        if self._running or idx <= 0:
            return
        raw_p = str(self.recent_combo.itemData(idx) or "")
        if not raw_p:
            return
        p = Path(raw_p)
        try:
            turns = load_transcript_file(p)
        except Exception as exc:
            self._set_status(f"Could not read file: {exc}")
            self._refresh_recent_transcripts()
            return
        self._source_path = p
        self._is_external_file = True
        self._source_label = p.name
        self._populate_turns(turns)

    def _sync_extra_bot_row(self) -> None:
        show_any = (not self.btn_add_vocab.isHidden()) or (not self.btn_resume_captions.isHidden())
        self._extra_bot_row.setVisible(show_any)

    def refresh_resume_state(self) -> None:
        running = bool(getattr(self.ctrl.worker, "running", False))
        self.btn_resume_captions.setVisible(not running)
        self._sync_extra_bot_row()

    def _resume_captions(self) -> None:
        if not getattr(self.ctrl.worker, "running", False):
            self.ctrl.toggle_live()
        self.refresh_resume_state()

    def _update_vocab_hints_button(self) -> None:
        suggestions = extract_vocab_suggestions(self._raw_markdown)
        if suggestions:
            self.btn_add_vocab.setText(f"+ Vocab ({len(suggestions)})")
            self.btn_add_vocab.setVisible(True)
        else:
            self.btn_add_vocab.setVisible(False)
        self._sync_extra_bot_row()

    def _apply_vocab_hints(self) -> None:
        suggestions = extract_vocab_suggestions(self._raw_markdown)
        if not suggestions:
            self._set_status("No 'heard => Replacement' suggestions found.")
            return
        updated, added = merge_custom_vocab(self.ctrl.cfg.custom_vocab, suggestions)
        if added <= 0:
            self._set_status(f"All {len(suggestions)} vocab hint(s) already in Custom Vocab.")
            return
        self.ctrl.cfg.custom_vocab = updated
        self.ctrl.apply_overlay_settings()
        if getattr(self.ctrl, "settings_win", None) is not None:
            self.ctrl.settings_win.refresh()
        self._set_status(f"Added {added} new Custom Vocab rule(s).")

    def _set_running(self, active: bool) -> None:
        self._running = bool(active)
        self.btn_run.setEnabled(not active)
        self.btn_cancel.setEnabled(active)
        self.btn_use_active.setEnabled(not active)
        self.btn_load_file.setEnabled(not active)
        self.recent_combo.setEnabled((not active) and self.recent_combo.count() > 1)

    def _build_options(self) -> AnalysisOptions:
        prov = str(self.provider_combo.currentData() or "ollama")
        start_i = int(self.start_ts_combo.currentData()) if (self.time_range_btn.isChecked() and self.start_ts_combo.count() > 0) else None
        end_i = int(self.end_ts_combo.currentData()) if (self.time_range_btn.isChecked() and self.end_ts_combo.count() > 0) else None
        sp_focus = str(self.speaker_focus_combo.currentData() or "")
        custom_p = self.custom_prompt_edit.text().strip() if self.custom_prompt_btn.isChecked() else ""
        return AnalysisOptions(
            provider=prov,
            model=self.model_combo.currentText().strip(),
            base_url=self.base_url_edit.text().strip() if prov == "openai_compat" else "",
            api_key_env=self.api_env_edit.text().strip() if prov == "openai_compat" else "",
            fast_no_think=self.fast_think_btn.isChecked(),
            modules={k: btn.isChecked() for k, btn in self._module_btns.items()},
            start_index=start_i,
            end_index=end_i,
            speaker_focus=sp_focus,
            isolate_speaker=bool(sp_focus and self.isolate_sp_btn.isChecked()),
            custom_prompt=custom_p,
        )

    def _start_analysis(self) -> None:
        if self._running:
            return
        if not self._turns and not self._is_external_file:
            self.reload_active_session()
        if not self._turns:
            self._set_status("No transcript lines yet. Capture speech or Load .txt first.")
            return

        self._save_preferences()
        opts = self._build_options()
        try:
            _filtered, llm_mods, has_custom, _want_stats = validate_analysis_options(self._turns, opts)
        except Exception as exc:
            self._set_status(f"Error: {exc}")
            return

        needs_llm = bool(llm_mods or has_custom)

        # Free GPU VRAM before local LLM inference if enabled (flushing any active logged words first)
        if (
            needs_llm
            and self.unload_gpu_btn.isChecked()
            and opts.provider in ("ollama", "lmstudio")
            and self.ctrl.has_loaded_gpu_models()
        ):
            if self.ctrl.worker.running and self.ctrl.cfg.transcript_logging_enabled:
                self.ctrl.transcript.force_flush(self.ctrl.cfg, logging_enabled=True)
            self._set_status("Unloading ASR GPU models to free VRAM for local LLM...")
            self.ctrl.unload_gpu_models()
            if not self._is_external_file:
                self.reload_active_session()

        self._cancel_evt.clear()
        self._raw_markdown = ""
        self._stream_buf.clear()
        self.btn_add_vocab.setVisible(False)
        self._sync_extra_bot_row()
        self.output_view.clear()
        self._set_running(True)
        self.refresh_resume_state()
        self._set_status("Running analysis...")

        turns_snapshot = list(self._turns)
        src_label = self._source_label
        auto_save_path = (
            derive_summary_path(self._source_path)
            if (self.auto_save_md_btn.isChecked() and self._source_path is not None)
            else None
        )

        def _worker() -> None:
            try:
                md = run_analysis(
                    turns_snapshot,
                    opts,
                    source_label=src_label,
                    cancel_evt=self._cancel_evt,
                    on_status=lambda msg: self._emit_safe(self._sig.status_text, msg),
                    on_token=lambda tok: self._emit_safe(self._sig.token_arrived, tok),
                )
                saved_str = ""
                if auto_save_path is not None:
                    saved = save_summary_markdown(auto_save_path, md)
                    saved_str = str(saved)
                self._emit_safe(self._sig.run_done, md, saved_str)
            except InterruptedError:
                self._emit_safe(self._sig.run_cancelled)
            except Exception as exc:
                self._emit_safe(self._sig.run_error, str(exc))

        threading.Thread(target=_worker, daemon=True, name="parakeet-analyzer-run").start()

    def _cancel_analysis(self) -> None:
        self._cancel_evt.set()
        self._set_status("Cancelling...")

    def _on_token(self, tok: str) -> None:
        self._stream_buf.append(tok)
        cur = self.output_view.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        cur.insertText(tok)
        self.output_view.setTextCursor(cur)

    def _on_run_done(self, md: str, saved_path: str) -> None:
        self._raw_markdown = md
        self._set_running(False)
        self._refresh_output_view()
        self._update_vocab_hints_button()
        self._refresh_recent_transcripts()
        self.refresh_resume_state()
        if saved_path:
            self._set_status(f"Done · Auto-saved to {Path(saved_path).name}")
        else:
            self._set_status("Done.")

    def _on_run_error(self, err: str) -> None:
        self._raw_markdown = "".join(self._stream_buf)
        self._set_running(False)
        self._update_vocab_hints_button()
        self.refresh_resume_state()
        self._set_status(f"Error: {err}")

    def _on_run_cancelled(self) -> None:
        self._raw_markdown = "".join(self._stream_buf)
        self._set_running(False)
        self._update_vocab_hints_button()
        self.refresh_resume_state()
        self._set_status("Cancelled.")

    def _refresh_output_view(self) -> None:
        if not self._raw_markdown:
            return
        if self.render_md_btn.isChecked():
            self.output_view.setMarkdown(self._raw_markdown)
        else:
            self.output_view.setPlainText(self._raw_markdown)

    def _copy_markdown(self) -> None:
        text = self._raw_markdown or self.output_view.toPlainText()
        if not text.strip():
            self._set_status("Nothing to copy yet.")
            return
        self.ctrl.qapp.clipboard().setText(text)
        self._set_status("Copied Markdown to clipboard.")

    def _save_markdown_as(self) -> None:
        text = self._raw_markdown or self.output_view.toPlainText()
        if not text.strip():
            self._set_status("Nothing to save yet.")
            return
        default_dir = self.ctrl.transcript.target_dir(self.ctrl.cfg)
        default_dir.mkdir(parents=True, exist_ok=True)
        default_path = (
            derive_summary_path(self._source_path)
            if self._source_path is not None
            else (default_dir / f"{Path(self.ctrl.transcript.default_filename()).stem}.summary.md")
        )
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Save Summary Markdown",
            str(default_path),
            "Markdown Files (*.md);;Text Files (*.txt);;All Files (*.*)",
        )
        if not chosen:
            return
        try:
            saved = save_summary_markdown(Path(chosen), text)
            self._set_status(f"Saved summary to {saved.name}")
        except Exception as exc:
            self._set_status(f"Save failed: {exc}")

    def closeEvent(self, event) -> None:
        self._closed = True
        self._cancel_evt.set()
        super().closeEvent(event)
