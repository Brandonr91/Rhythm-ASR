"""Stitch iOS grouped-card SettingsWindow (Look, Captions & Audio, Transcript)."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import (
    QEvent,
    QSize,
    Qt,
    QTimer,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QKeySequence,
    QShortcut,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFontComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from rhythm_asr.gui_config import (
    LOOK_PRESETS,
    MODEL_PRESETS,
    SOURCE_LANGUAGES,
    SUBTITLE_LANGUAGES,
    apply_look_preset,
    apply_model_preset,
    save_config,
)
from rhythm_asr.ios_widgets import (
    IOSCard,
    IOSColorChip,
    IOSDisclosureSection,
    IOSPillToggle,
    IOSQuickActionButton,
    IOSSegmentedControl,
    IOSStepper,
    IOSToggleSwitch,
    StatusDot,
    make_section_header,
    make_vector_icon,
)
from rhythm_asr.speaker_id import SpeakerDiarizer, speaker_color
from rhythm_asr.text_format import (
    VOCAB_PACKS_DIR,
    VocabPackInfo,
    extract_log_speaker,
    find_match_spans,
    list_vocab_packs,
    parse_vocab_entries,
    render_log_line_spans_html,
    resolve_effective_vocab_text,
    sanitize_vocab_pack_id,
    search_transcript_entries,
    validate_vocab_pack_text,
)
from rhythm_asr.ui_theme import UI_THEMES, get_palette

if TYPE_CHECKING:
    from rhythm_asr.gui_config import OverlayConfig
    from rhythm_asr.overlay_app import OverlayApp


_DOT_COLORS = {
    "live": "#7AE59B",
    "loading": "#F2C14E",
    "error": "#FF6B6B",
    "off": "#8A8F99",
}


class SettingsWindow(QWidget):
    """Stitch iOS grouped-card Settings panel: Look, Captions & Audio, Transcript."""

    def __init__(self, app_ctrl: "OverlayApp") -> None:
        super().__init__(None)
        self.ctrl = app_ctrl
        self.setWindowTitle("Rhythm-ASR - Settings")
        self.setMinimumWidth(548)
        self.resize(560, 880)
        self._did_initial_fit = False
        self._syncing = False
        self._switches: list[IOSToggleSwitch] = []
        self._rendered_log_count: int = 0
        self._rendered_lines: list[str] = []
        self._rendered_display_pairs: list[tuple[int, str]] = []
        self._rendered_theme: str = ""
        self._transcript_dirty: bool = False
        self._max_log_lines: int = 400
        self._max_extra_selections: int = 600
        self._follow_log: bool = True
        self._programmatic_scroll: bool = False
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.setInterval(0)
        self._scroll_timer.timeout.connect(self._scroll_log_to_bottom)
        self._log_sync_timer = QTimer(self)
        self._log_sync_timer.setSingleShot(True)
        self._log_sync_timer.setInterval(40)
        self._log_sync_timer.timeout.connect(self._on_scheduled_transcript_sync)
        self._search_hits: list[tuple[int, int]] = []  # [(full_entry_idx, local_span_idx), ...]
        self._active_match_idx: int = -1
        self._last_search_query: str = ""
        self._last_search_speaker: str = ""
        self._rendered_row_by_entry: dict[int, int] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_header())

        self.stack = QStackedWidget()
        self.stack.addWidget(self._wrap_scroll(self._build_look_tab()))
        self.stack.addWidget(self._wrap_scroll(self._build_captions_tab()))
        self.stack.addWidget(self._wrap_scroll(self._build_transcript_tab()))
        root.addWidget(self.stack, 1)

        root.addWidget(self._build_footer())

        self._sc_find = QShortcut(QKeySequence.StandardKey.Find, self)
        self._sc_find.activated.connect(self._focus_log_search)
        self._sc_next_hit = QShortcut(QKeySequence("F3"), self)
        self._sc_next_hit.activated.connect(lambda: self._step_log_match(+1))
        self._sc_prev_hit = QShortcut(QKeySequence("Shift+F3"), self)
        self._sc_prev_hit.activated.connect(lambda: self._step_log_match(-1))

        self.apply_theme(self.ctrl.cfg.ui_theme)
        self.refresh()

    def _new_switch(self, slot) -> IOSToggleSwitch:
        sw = IOSToggleSwitch()
        sw.toggled.connect(slot)
        self._switches.append(sw)
        return sw

    @staticmethod
    def _compact_combo(combo: QComboBox, max_w: int = 200) -> QComboBox:
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(8)
        combo.setMaximumWidth(max_w)
        return combo

    @staticmethod
    def _wrap_scroll(inner: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(inner)
        return area

    # ------------------------------------------------------------------ Header
    def _build_header(self) -> QFrame:
        hdr = QFrame()
        hdr.setObjectName("iosHeader")
        col = QVBoxLayout(hdr)
        col.setContentsMargins(16, 14, 16, 12)
        col.setSpacing(10)

        # Top status row
        top = QHBoxLayout()
        top.setSpacing(8)

        self.status_dot = StatusDot(_DOT_COLORS["live"])
        dot_wrap = QVBoxLayout()
        dot_wrap.setContentsMargins(0, 5, 0, 0)
        dot_wrap.addWidget(self.status_dot, 0, Qt.AlignmentFlag.AlignTop)
        dot_wrap.addStretch(1)
        top.addLayout(dot_wrap)

        info = QVBoxLayout()
        info.setContentsMargins(0, 0, 0, 0)
        info.setSpacing(2)

        title_row = QHBoxLayout()
        title_row.setSpacing(6)
        self.status_title = QLabel("Starting")
        self.status_title.setObjectName("iosStatusTitle")
        self.status_badge = QLabel("GPU 80ms+80ms")
        self.status_badge.setObjectName("iosStatusBadge")
        title_row.addWidget(self.status_title)
        title_row.addWidget(self.status_badge)
        title_row.addStretch(1)
        info.addLayout(title_row)

        self.device_sub = QLabel("Windows Default Output [Loopback]")
        self.device_sub.setObjectName("iosDeviceSub")
        info.addWidget(self.device_sub)
        top.addLayout(info, 1)

        right_btns = QHBoxLayout()
        right_btns.setSpacing(6)
        self.btn_theme = QPushButton("Dark")
        self.btn_theme.setObjectName("themePillBtn")
        self.btn_theme.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_theme.setToolTip("Switch UI theme (Light / Dark / OLED)")
        self.btn_theme.clicked.connect(self._open_theme_menu)

        self.btn_quit = QPushButton("Quit")
        self.btn_quit.setObjectName("dangerBtn")
        self.btn_quit.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_quit.setToolTip("Quit Rhythm-ASR completely")
        self.btn_quit.clicked.connect(self.ctrl.qapp.quit)

        right_btns.addWidget(self.btn_theme)
        right_btns.addWidget(self.btn_quit)
        top.addLayout(right_btns)
        col.addLayout(top)

        # Primary Pause/Resume pill + on-demand Unload GPU pill (shown when paused with models loaded)
        toggle_row = QHBoxLayout()
        toggle_row.setContentsMargins(0, 0, 0, 0)
        toggle_row.setSpacing(8)
        self.btn_toggle = QPushButton("Pause Captions (Ctrl+Alt+S)")
        self.btn_toggle.setObjectName("primaryBtn")
        self.btn_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle.clicked.connect(self.ctrl.toggle_live)
        self.btn_unload_gpu = QPushButton("Unload GPU")
        self.btn_unload_gpu.setObjectName("dangerBtn")
        self.btn_unload_gpu.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_unload_gpu.setToolTip("Release loaded GPU models from VRAM (~6 GB) while paused")
        self.btn_unload_gpu.clicked.connect(self.ctrl.unload_gpu_models)
        self.btn_unload_gpu.setVisible(False)
        toggle_row.addWidget(self.btn_toggle, 1)
        toggle_row.addWidget(self.btn_unload_gpu)
        col.addLayout(toggle_row)

        # 4-column Stitch quick action icon tiles
        q_row = QHBoxLayout()
        q_row.setContentsMargins(0, 0, 0, 0)
        q_row.setSpacing(8)

        self.btn_locate = IOSQuickActionButton("Locate", "locate")
        self.btn_locate.setToolTip("Flash overlay guide frame (5s)")
        self.btn_locate.clicked.connect(self.ctrl.locate_box)

        self.btn_test = IOSQuickActionButton("Test", "test")
        self.btn_test.setToolTip("Show preview caption on overlay")
        self.btn_test.clicked.connect(self.ctrl.show_test_caption)

        self.btn_lock = IOSQuickActionButton("Lock", "lock_open")
        self.btn_lock.setToolTip("Lock / Unlock click-through (Ctrl+Alt+L)")
        self.btn_lock.clicked.connect(self.ctrl.toggle_lock)

        self.btn_snap = IOSQuickActionButton("Snap", "snap")
        self.btn_snap.setToolTip("Snap overlay to bottom center")
        self.btn_snap.clicked.connect(self.ctrl.overlay.snap_bottom_center)

        self._quick_tiles = (self.btn_locate, self.btn_test, self.btn_lock, self.btn_snap)
        for tile in self._quick_tiles:
            q_row.addWidget(tile, 1)
        col.addLayout(q_row)

        # Segmented iOS tab bar (double '&&' escapes Qt mnemonic shortcut)
        self.seg_tabs = IOSSegmentedControl(compact=False)
        self.seg_tabs.add_segment("Look", 0)
        self.seg_tabs.add_segment("Captions && Audio", 1)
        self.seg_tabs.add_segment("Transcript", 2)
        self.seg_tabs.changed.connect(self._on_tab_changed)
        col.addWidget(self.seg_tabs)

        return hdr

    def _build_footer(self) -> QFrame:
        foot = QFrame()
        foot.setObjectName("iosFooter")
        lay = QVBoxLayout(foot)
        lay.setContentsMargins(12, 8, 12, 9)
        lbl = QLabel(
            "Hotkeys: Ctrl+Alt+S (pause) · Ctrl+Alt+L (lock)\n"
            "Ctrl+Alt+H (hide) · Ctrl+Alt+C (copy)"
        )
        lbl.setObjectName("helpFooter")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(lbl)
        return foot

    def _open_theme_menu(self) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(self.styleSheet())
        for tname in UI_THEMES:
            act = menu.addAction(f"✓  {tname}" if tname == self.ctrl.cfg.ui_theme else f"    {tname}")
            act.triggered.connect(lambda _=False, t=tname: self.ctrl.apply_ui_theme(t))
        menu.exec(self.btn_theme.mapToGlobal(self.btn_theme.rect().bottomLeft()))

    # ------------------------------------------------------------------ Tab 1: Look
    def _build_look_tab(self) -> QWidget:
        w = QWidget()
        col = QVBoxLayout(w)
        col.setContentsMargins(16, 8, 16, 16)
        col.setSpacing(6)

        # PRESET & TYPOGRAPHY
        col.addWidget(make_section_header("Preset & Typography"))
        typo_card = IOSCard()

        preset_row = QWidget()
        pr_lay = QHBoxLayout(preset_row)
        pr_lay.setContentsMargins(0, 0, 0, 0)
        pr_lay.setSpacing(8)
        p_left = QVBoxLayout()
        p_left.setContentsMargins(0, 0, 0, 0)
        p_left.setSpacing(4)
        p_lbl = QLabel("Preset")
        p_lbl.setObjectName("iosRowTitle")
        self.preset_combo = QComboBox()
        for name in LOOK_PRESETS:
            self.preset_combo.addItem(name)
        p_left.addWidget(p_lbl)
        p_left.addWidget(self.preset_combo)
        btn_apply_preset = QPushButton("Apply Preset")
        btn_apply_preset.setObjectName("tintActionBtn")
        btn_apply_preset.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_apply_preset.setFixedWidth(104)
        btn_apply_preset.clicked.connect(self._on_apply_preset)
        pr_lay.addLayout(p_left, 1)
        pr_lay.addWidget(btn_apply_preset, 0, Qt.AlignmentFlag.AlignBottom)
        typo_card.add_widget_row(preset_row)

        self.font_combo = QFontComboBox()
        self.font_combo.setObjectName("iosInlineCombo")
        self._compact_combo(self.font_combo, 195)
        self.font_combo.currentFontChanged.connect(self._on_look_changed)
        typo_card.add_row("Font Family", self.font_combo)

        style_wrap = QWidget()
        sr = QHBoxLayout(style_wrap)
        sr.setContentsMargins(0, 0, 0, 0)
        sr.setSpacing(6)
        self.bold_btn = IOSPillToggle("Bold", tint=False)
        self.italic_btn = IOSPillToggle("Italic", tint=False)
        self.upper_btn = IOSPillToggle("CAPS", tint=False)
        for btn in (self.bold_btn, self.italic_btn, self.upper_btn):
            btn.toggled.connect(self._on_look_changed)
            sr.addWidget(btn)
        typo_card.add_row("Style", style_wrap)

        self.font_stepper = IOSStepper(16, 96, 1, 0, suffix=" px", value=36, min_label_width=52)
        self.font_stepper.valueChanged.connect(self._on_look_changed)
        typo_card.add_row("Font Size", self.font_stepper)

        self.spacing_stepper = IOSStepper(1.0, 1.8, 0.05, 2, value=1.15, min_label_width=52)
        self.spacing_stepper.valueChanged.connect(self._on_look_changed)
        typo_card.add_row("Line Spacing", self.spacing_stepper)

        self.align_seg = IOSSegmentedControl(compact=True)
        self.align_seg.add_segment("Left", "left")
        self.align_seg.add_segment("Center", "center")
        self.align_seg.add_segment("Right", "right")
        self.align_seg.changed.connect(lambda _i, _d: self._on_look_changed())
        typo_card.add_row("Alignment", self.align_seg)
        col.addWidget(typo_card)

        # COLORS & OUTLINE
        col.addWidget(make_section_header("Colors & Outline"))
        col_card = IOSCard()

        color_wrap = QWidget()
        cr = QHBoxLayout(color_wrap)
        cr.setContentsMargins(0, 0, 0, 0)
        cr.setSpacing(6)
        self.btn_text_color = IOSColorChip("")
        self.btn_text_color.setToolTip("Main caption window text color")
        self.btn_text_color.clicked.connect(lambda: self._pick_color("text_color"))
        self.btn_outline_color = IOSColorChip("")
        self.btn_outline_color.setToolTip("Main caption outline color")
        self.btn_outline_color.clicked.connect(lambda: self._pick_color("outline_color"))
        cr.addWidget(self.btn_text_color)
        cr.addWidget(self.btn_outline_color)
        col_card.add_row("Caption Text & Outline", color_wrap)

        tx_color_wrap = QWidget()
        tx_cr = QHBoxLayout(tx_color_wrap)
        tx_cr.setContentsMargins(0, 0, 0, 0)
        tx_cr.setSpacing(6)
        self.btn_transcript_text_color = IOSColorChip("")
        self.btn_transcript_text_color.setToolTip("Transcript log body text color")
        self.btn_transcript_text_color.clicked.connect(lambda: self._pick_color("transcript_text_color"))
        self.btn_transcript_text_reset = QPushButton("Auto")
        self.btn_transcript_text_reset.setObjectName("iosGhostBtn")
        self.btn_transcript_text_reset.clicked.connect(lambda: self._reset_color("transcript_text_color"))
        tx_cr.addWidget(self.btn_transcript_text_color)
        tx_cr.addWidget(self.btn_transcript_text_reset)
        col_card.add_row("Transcript Box Text", tx_color_wrap)

        tr_color_wrap = QWidget()
        tr_cr = QHBoxLayout(tr_color_wrap)
        tr_cr.setContentsMargins(0, 0, 0, 0)
        tr_cr.setSpacing(6)
        self.btn_translation_text_color = IOSColorChip("")
        self.btn_translation_text_color.setToolTip("Translation text color (overlay, /obs, and transcript)")
        self.btn_translation_text_color.clicked.connect(lambda: self._pick_color("translation_text_color"))
        self.btn_translation_text_reset = QPushButton("Auto")
        self.btn_translation_text_reset.setObjectName("iosGhostBtn")
        self.btn_translation_text_reset.clicked.connect(lambda: self._reset_color("translation_text_color"))
        tr_cr.addWidget(self.btn_translation_text_color)
        tr_cr.addWidget(self.btn_translation_text_reset)
        col_card.add_row("Translation Text", tr_color_wrap)

        self.text_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.text_opacity_slider.setRange(30, 100)
        self.text_opacity_slider.valueChanged.connect(self._on_look_changed)
        self.text_opacity_lbl = QLabel("100%")
        col_card.add_slider_row("Text Opacity", self.text_opacity_lbl, self.text_opacity_slider)

        self.outline_stepper = IOSStepper(0.0, 6.0, 0.5, 2, suffix=" px", value=2.0, min_label_width=58)
        self.outline_stepper.valueChanged.connect(self._on_look_changed)
        col_card.add_row("Outline Width", self.outline_stepper)

        # Collapsible Shadow disclosure row (Stitch)
        self.shadow_disc = IOSDisclosureSection("Shadow", "1.50 px · 3.00 px soft", stacked_summary=False)
        shadow_wrap = QWidget()
        sh = QHBoxLayout(shadow_wrap)
        sh.setContentsMargins(0, 0, 0, 0)
        sh.setSpacing(8)
        self.shadow_off_spin = QDoubleSpinBox()
        self.shadow_off_spin.setRange(0.0, 6.0)
        self.shadow_off_spin.setSingleStep(0.5)
        self.shadow_off_spin.setPrefix("Offset ")
        self.shadow_off_spin.setSuffix(" px")
        self.shadow_off_spin.valueChanged.connect(self._on_look_changed)
        self.shadow_soft_spin = QDoubleSpinBox()
        self.shadow_soft_spin.setRange(0.0, 10.0)
        self.shadow_soft_spin.setSingleStep(0.5)
        self.shadow_soft_spin.setPrefix("Soft ")
        self.shadow_soft_spin.setSuffix(" px")
        self.shadow_soft_spin.valueChanged.connect(self._on_look_changed)
        sh.addWidget(self.shadow_off_spin, 1)
        sh.addWidget(self.shadow_soft_spin, 1)
        self.shadow_disc.body_lay.addWidget(shadow_wrap)
        col_card.add_widget_row(self.shadow_disc, pad_x=0, pad_y=0)
        col.addWidget(col_card)

        # LIVE WORD HIGHLIGHTS (all 3 independently selectable or stackable at once)
        col.addWidget(make_section_header("Live Word Highlights"))
        hl_card = IOSCard()

        hl_hdr = QWidget()
        hl_hdr_lay = QHBoxLayout(hl_hdr)
        hl_hdr_lay.setContentsMargins(0, 0, 0, 0)
        hl_hdr_lay.setSpacing(8)
        hl_hdr_lbl = QLabel("Highlight modes (stackable: Keyword > Entity > Noun)")
        hl_hdr_lbl.setObjectName("iosMonoMuted")
        self.btn_hl_all_on = QPushButton("All On")
        self.btn_hl_all_on.setObjectName("iosGhostBtn")
        self.btn_hl_all_on.clicked.connect(lambda: self._set_all_overlay_highlights(True))
        self.btn_hl_all_off = QPushButton("All Off")
        self.btn_hl_all_off.setObjectName("iosGhostBtn")
        self.btn_hl_all_off.clicked.connect(lambda: self._set_all_overlay_highlights(False))
        hl_hdr_lay.addWidget(hl_hdr_lbl, 1)
        hl_hdr_lay.addWidget(self.btn_hl_all_on)
        hl_hdr_lay.addWidget(self.btn_hl_all_off)
        hl_card.add_widget_row(hl_hdr)

        hl_ent_wrap = QWidget()
        hl_ent_lay = QHBoxLayout(hl_ent_wrap)
        hl_ent_lay.setContentsMargins(0, 0, 0, 0)
        hl_ent_lay.setSpacing(8)
        self.btn_hl_entity_color = IOSColorChip("")
        self.btn_hl_entity_color.setToolTip("Entity / proper noun / vocab highlight color")
        self.btn_hl_entity_color.clicked.connect(lambda: self._pick_color("overlay_highlight_entity_color"))
        self.hl_entities_switch = IOSToggleSwitch()
        self.hl_entities_switch.toggled.connect(self._on_look_changed)
        self._switches.append(self.hl_entities_switch)
        hl_ent_lay.addWidget(self.btn_hl_entity_color)
        hl_ent_lay.addWidget(self.hl_entities_switch)
        hl_card.add_row(
            "Entities, Names & Vocab",
            hl_ent_wrap,
            subtitle="Proper nouns, acronyms, numbers, and active vocab pack terms",
        )

        self.hl_nouns_switch = IOSToggleSwitch()
        self.hl_nouns_switch.toggled.connect(self._on_look_changed)
        self._switches.append(self.hl_nouns_switch)
        hl_card.add_row(
            "Subtle Bionic Noun Contrast",
            self.hl_nouns_switch,
            subtitle="Keeps settled English nouns crisp while gently softening filler words",
        )

        hl_kw_wrap = QWidget()
        hl_kw_lay = QHBoxLayout(hl_kw_wrap)
        hl_kw_lay.setContentsMargins(0, 0, 0, 0)
        hl_kw_lay.setSpacing(8)
        self.btn_hl_keyword_color = IOSColorChip("")
        self.btn_hl_keyword_color.setToolTip("Keyword Watch overlay highlight color")
        self.btn_hl_keyword_color.clicked.connect(lambda: self._pick_color("overlay_highlight_keyword_color"))
        self.hl_keywords_switch = IOSToggleSwitch()
        self.hl_keywords_switch.toggled.connect(self._on_look_changed)
        self._switches.append(self.hl_keywords_switch)
        hl_kw_lay.addWidget(self.btn_hl_keyword_color)
        hl_kw_lay.addWidget(self.hl_keywords_switch)
        hl_card.add_row(
            "Keyword Watch on Overlay",
            hl_kw_wrap,
            subtitle="Highlights your Keyword Watch terms directly on desktop overlay & /obs",
        )
        col.addWidget(hl_card)

        # BACKGROUND
        col.addWidget(make_section_header("Background"))
        bg_card = IOSCard()

        self.bg_combo = QComboBox()
        self.bg_combo.setObjectName("iosInlineCombo")
        self.bg_combo.addItem("None (OLED Pitch Black)", "none")
        self.bg_combo.addItem("Per-Line Pill", "line")
        self.bg_combo.addItem("Full Block", "block")
        self._compact_combo(self.bg_combo, 205)
        self.bg_combo.currentIndexChanged.connect(self._on_look_changed)
        bg_card.add_row("Background", self.bg_combo)

        bg_style = QWidget()
        bgl = QVBoxLayout(bg_style)
        bgl.setContentsMargins(0, 0, 0, 0)
        bgl.setSpacing(8)
        bg_top = QHBoxLayout()
        bg_top.setContentsMargins(0, 0, 0, 0)
        bg_top.setSpacing(6)
        bg_lbl = QLabel("BG Style")
        bg_lbl.setObjectName("iosRowTitle")
        self.btn_bg_color = IOSColorChip("")
        self.btn_bg_color.clicked.connect(lambda: self._pick_color("background_color"))
        self.radius_spin = QSpinBox()
        self.radius_spin.setRange(0, 24)
        self.radius_spin.setPrefix("R ")
        self.radius_spin.setSuffix(" px")
        self.radius_spin.valueChanged.connect(self._on_look_changed)
        bg_top.addWidget(bg_lbl)
        bg_top.addStretch(1)
        bg_top.addWidget(self.btn_bg_color)
        bg_top.addWidget(self.radius_spin)

        bg_bot = QHBoxLayout()
        bg_bot.setContentsMargins(0, 0, 0, 0)
        bg_bot.setSpacing(8)
        self.bg_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.bg_opacity_slider.setRange(0, 100)
        self.bg_opacity_slider.valueChanged.connect(self._on_look_changed)
        self.bg_opacity_lbl = QLabel("60%")
        self.bg_opacity_lbl.setObjectName("iosMonoMuted")
        bg_bot.addWidget(self.bg_opacity_slider, 1)
        bg_bot.addWidget(self.bg_opacity_lbl)

        bgl.addLayout(bg_top)
        bgl.addLayout(bg_bot)
        bg_card.add_widget_row(bg_style)
        col.addWidget(bg_card)

        # CAPTION FLOW & LAYOUT (Moved into Look tab per Stitch redesign)
        col.addWidget(make_section_header("Caption Flow & Layout"))
        flow_card = IOSCard()

        self.flow_combo = QComboBox()
        self.flow_combo.setObjectName("iosInlineCombo")
        self.flow_combo.addItem("Roll-up (smooth)", "rollup")
        self.flow_combo.addItem("Pop-on (page clear)", "pop")
        self.flow_combo.currentIndexChanged.connect(self._on_captions_changed)
        flow_card.add_row("Caption Flow", self.flow_combo)

        self.anim_rollup_switch = self._new_switch(self._on_captions_changed)
        flow_card.add_row("Smooth roll-up slide animation", self.anim_rollup_switch)

        self.fade_spin = QSpinBox()
        self.fade_spin.setRange(0, 600)
        self.fade_spin.setSingleStep(30)
        self.fade_spin.setSuffix(" ms")
        self.fade_spin.valueChanged.connect(self._on_captions_changed)
        flow_card.add_row("Fade-Out Duration", self.fade_spin)

        lc_wrap = QWidget()
        lc_lay = QHBoxLayout(lc_wrap)
        lc_lay.setContentsMargins(0, 0, 0, 0)
        lc_lay.setSpacing(6)
        self.lines_spin = QSpinBox()
        self.lines_spin.setRange(1, 6)
        self.lines_spin.setSuffix(" lines")
        self.lines_spin.valueChanged.connect(self._on_captions_changed)
        self.chars_spin = QSpinBox()
        self.chars_spin.setRange(20, 100)
        self.chars_spin.setSuffix(" chars")
        self.chars_spin.valueChanged.connect(self._on_captions_changed)
        lc_lay.addWidget(self.lines_spin)
        lc_lay.addWidget(self.chars_spin)
        flow_card.add_row("Max Lines / Chars", lc_wrap)

        self.width_spin = QSpinBox()
        self.width_spin.setRange(240, 3840)
        self.width_spin.setSingleStep(40)
        self.width_spin.setSuffix(" px")
        self.width_spin.valueChanged.connect(self._on_captions_changed)
        flow_card.add_row("Overlay Width", self.width_spin)

        self.clear_spin = QDoubleSpinBox()
        self.clear_spin.setRange(1.0, 30.0)
        self.clear_spin.setSingleStep(0.5)
        self.clear_spin.setSuffix(" s")
        self.clear_spin.valueChanged.connect(self._on_captions_changed)
        flow_card.add_row("Clear After Silence", self.clear_spin)
        col.addWidget(flow_card)

        col.addStretch(1)
        return w

    # ------------------------------------------------------------------ Tab 2: Captions & Audio
    def _build_captions_tab(self) -> QWidget:
        w = QWidget()
        col = QVBoxLayout(w)
        col.setContentsMargins(16, 8, 16, 16)
        col.setSpacing(6)

        # MODEL & ENGINE
        col.addWidget(make_section_header("Model & Engine"))
        mod_card = IOSCard()

        mp_wrap = QWidget()
        mp_lay = QHBoxLayout(mp_wrap)
        mp_lay.setContentsMargins(0, 0, 0, 0)
        mp_lay.setSpacing(8)
        mp_left = QVBoxLayout()
        mp_left.setContentsMargins(0, 0, 0, 0)
        mp_left.setSpacing(4)
        mp_lbl = QLabel("Model Preset")
        mp_lbl.setObjectName("iosRowTitle")
        self.model_preset_combo = QComboBox()
        for name in MODEL_PRESETS:
            self.model_preset_combo.addItem(name)
        self._compact_combo(self.model_preset_combo, 340)
        mp_left.addWidget(mp_lbl)
        mp_left.addWidget(self.model_preset_combo)
        btn_apply_mp = QPushButton("Apply Preset")
        btn_apply_mp.setObjectName("tintActionBtn")
        btn_apply_mp.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_apply_mp.setFixedWidth(104)
        btn_apply_mp.clicked.connect(self._on_apply_model_preset)
        mp_lay.addLayout(mp_left, 1)
        mp_lay.addWidget(btn_apply_mp, 0, Qt.AlignmentFlag.AlignBottom)
        mod_card.add_widget_row(mp_wrap)

        self.step_combo = QComboBox()
        self.step_combo.setObjectName("iosInlineCombo")
        self.step_combo.addItem("80 ms · Ultra-Fast", 1)
        self.step_combo.addItem("160 ms · Fast", 2)
        self.step_combo.addItem("240 ms · Balanced", 3)
        self._compact_combo(self.step_combo, 195)
        self.step_combo.setMinimumWidth(155)
        self.step_combo.currentIndexChanged.connect(self._on_engine_tuning_changed)
        mod_card.add_row("GPU Step Latency", self.step_combo)

        self.lookahead_combo = QComboBox()
        self.lookahead_combo.setObjectName("iosInlineCombo")
        self.lookahead_combo.addItem("80 ms · Fast", 8)
        self.lookahead_combo.addItem("160 ms · Standard", 16)
        self._compact_combo(self.lookahead_combo, 195)
        self.lookahead_combo.setMinimumWidth(155)
        self.lookahead_combo.currentIndexChanged.connect(self._on_engine_tuning_changed)
        mod_card.add_row("Model Lookahead", self.lookahead_combo)

        self.capture_block_combo = QComboBox()
        self.capture_block_combo.setObjectName("iosInlineCombo")
        self.capture_block_combo.addItem("5 ms · Ultra-Low", 5)
        self.capture_block_combo.addItem("10 ms · Native", 10)
        self.capture_block_combo.addItem("25 ms · Relaxed", 25)
        self._compact_combo(self.capture_block_combo, 195)
        self.capture_block_combo.setMinimumWidth(155)
        self.capture_block_combo.currentIndexChanged.connect(self._on_capture_block_changed)
        mod_card.add_row("WASAPI Capture Block", self.capture_block_combo)

        self.agc_switch = self._new_switch(self._on_engine_tuning_changed)
        mod_card.add_row(
            "Audio Auto-Gain Leveler",
            self.agc_switch,
            subtitle="Lifts quiet X Spaces & YouTube voices",
        )

        self.refiner_switch = self._new_switch(self._on_captions_changed)
        _, self.refiner_sub_lbl = mod_card.add_row(
            "2nd-Pass GPU Polish",
            self.refiner_switch,
            subtitle="Parakeet TDT v3 (Multi) · FP32",
        )

        ref_sel = QWidget()
        rs_lay = QHBoxLayout(ref_sel)
        rs_lay.setContentsMargins(0, 0, 0, 0)
        rs_lay.setSpacing(6)
        self.refiner_model_combo = QComboBox()
        self.refiner_model_combo.addItem("Cohere 2B (Multi)", "cohere-2b")
        self.refiner_model_combo.addItem("Cohere Nano (Multi)", "cohere-nano")
        self.refiner_model_combo.addItem("TDT v2 (0.6B EN)", "tdt-v2")
        self.refiner_model_combo.addItem("TDT v3 (0.6B Multi)", "tdt-v3")
        self.refiner_model_combo.addItem("Canary 1B v2 (Multi)", "canary-1b")
        self._compact_combo(self.refiner_model_combo, 185)
        self.refiner_model_combo.setMinimumWidth(168)
        self.refiner_model_combo.currentIndexChanged.connect(self._on_refiner_prec_changed)
        self.refiner_prec_combo = QComboBox()
        self.refiner_prec_combo.addItem("FP32", "fp32")
        self.refiner_prec_combo.addItem("Q4F16", "q4f16")
        self.refiner_prec_combo.addItem("INT8", "int8")
        self._compact_combo(self.refiner_prec_combo, 82)
        self.refiner_prec_combo.setMinimumWidth(74)
        self.refiner_prec_combo.currentIndexChanged.connect(self._on_refiner_prec_changed)
        rs_lay.addWidget(self.refiner_model_combo)
        rs_lay.addWidget(self.refiner_prec_combo)
        mod_card.add_row("Refiner Model", ref_sel)

        self.overlay_polish_switch = self._new_switch(self._on_captions_changed)
        mod_card.add_row(
            "Retroactive Overlay Polish",
            self.overlay_polish_switch,
            subtitle="Refines finished sentences right on screen",
        )

        self.adv_refiner_disc = IOSDisclosureSection(
            "Advanced Pass 2 & Pass 3 Refiner",
            "6.0s timeout · 0.40 retention · Pass 3 OFF",
            stacked_summary=True,
        )
        adv_ref_card = IOSCard()
        self.refiner_timeout_spin = QDoubleSpinBox()
        self.refiner_timeout_spin.setRange(1.0, 20.0)
        self.refiner_timeout_spin.setSingleStep(0.5)
        self.refiner_timeout_spin.setDecimals(1)
        self.refiner_timeout_spin.setSuffix(" s")
        self.refiner_timeout_spin.valueChanged.connect(self._on_captions_changed)
        adv_ref_card.add_row(
            "Pass 2 Timeout Ceiling",
            self.refiner_timeout_spin,
            subtitle="Soft latency budget before falling back cleanly to Pass 1",
        )
        self.refiner_retention_spin = QDoubleSpinBox()
        self.refiner_retention_spin.setRange(0.00, 0.85)
        self.refiner_retention_spin.setSingleStep(0.05)
        self.refiner_retention_spin.setDecimals(2)
        self.refiner_retention_spin.valueChanged.connect(self._on_captions_changed)
        adv_ref_card.add_row(
            "Min Pass 1 Word Retention",
            self.refiner_retention_spin,
            subtitle="Diff-guard floor preventing Pass 2 over-rewrites or truncations",
        )
        self.pass3_enabled_switch = self._new_switch(self._on_captions_changed)
        adv_ref_card.add_row(
            "3rd-Pass Context Copy-Editor",
            self.pass3_enabled_switch,
            subtitle="Opt-in 5-min context LLM polish + 5x60s RAM audio ring (~9.2 MB RAM, 0 MB extra VRAM)",
        )
        pass3_win_row = QWidget()
        pass3_win_lay = QHBoxLayout(pass3_win_row)
        pass3_win_lay.setContentsMargins(0, 0, 0, 0)
        pass3_win_lay.setSpacing(4)
        self.pass3_preset_btns: list[tuple[int, IOSPillToggle]] = []
        for preset_s in (30, 45, 60):
            pbtn = IOSPillToggle(f"{preset_s}s", tint=True)
            pbtn.clicked.connect(lambda _checked=False, s=preset_s: self._set_pass3_window_preset(s))
            pass3_win_lay.addWidget(pbtn)
            self.pass3_preset_btns.append((preset_s, pbtn))
        self.pass3_window_spin = QSpinBox()
        self.pass3_window_spin.setRange(30, 60)
        self.pass3_window_spin.setSingleStep(5)
        self.pass3_window_spin.setSuffix(" s")
        self.pass3_window_spin.setFixedWidth(74)
        self.pass3_window_spin.valueChanged.connect(self._on_captions_changed)
        pass3_win_lay.addWidget(self.pass3_window_spin)
        adv_ref_card.add_row(
            "Pass 3 Lookback Window",
            pass3_win_row,
            subtitle="Contiguous settled same-speaker block span (30 to 60 s)",
        )
        self.pass3_retention_spin = QDoubleSpinBox()
        self.pass3_retention_spin.setRange(0.60, 0.95)
        self.pass3_retention_spin.setSingleStep(0.02)
        self.pass3_retention_spin.setDecimals(2)
        self.pass3_retention_spin.valueChanged.connect(self._on_captions_changed)
        adv_ref_card.add_row(
            "Pass 3 Min Token Retention",
            self.pass3_retention_spin,
            subtitle="Fail-closed verbatim floor (0.60 to 0.95) rejecting summaries or inventions",
        )
        self.pass3b_recluster_switch = self._new_switch(self._on_captions_changed)
        adv_ref_card.add_row(
            "5-Min Speaker Re-Clustering (Pass 3B)",
            self.pass3b_recluster_switch,
            subtitle="Retroactively merges ghost splits & fixes turn speaker labels over 5x60s RAM ring (+0 MB VRAM)",
        )
        self.pass3b_ensemble_switch = self._new_switch(self._on_captions_changed)
        adv_ref_card.add_row(
            "Pass 3B Dual-Model Ensemble (B6)",
            self.pass3b_ensemble_switch,
            subtitle="Opt-in ReDimNet2+ & ReDimNet2-B6 consensus (+0.9 GB VRAM when ReDimNet2B6.onnx is installed)",
        )
        self.pass3a_redecode_switch = self._new_switch(self._on_captions_changed)
        adv_ref_card.add_row(
            "30s Acoustic Beam Re-Decode (Pass 3A)",
            self.pass3a_redecode_switch,
            subtitle="Re-decodes unbroken 25-35s spans from 5x60s RAM ring with beam search & Pass 2 preemption",
        )
        pass3a_beam_row = QWidget()
        pass3a_beam_lay = QHBoxLayout(pass3a_beam_row)
        pass3a_beam_lay.setContentsMargins(0, 0, 0, 0)
        pass3a_beam_lay.setSpacing(6)
        self.pass3a_beam_btns: list[tuple[int, IOSPillToggle]] = []
        for b_val in (2, 3, 4):
            bbtn = IOSPillToggle(f"Beam {b_val}", tint=True)
            bbtn.clicked.connect(lambda _checked=False, b=b_val: self._set_pass3_beam_size(b))
            pass3a_beam_lay.addWidget(bbtn)
            self.pass3a_beam_btns.append((b_val, bbtn))
        adv_ref_card.add_row(
            "Pass 3A Beam Width",
            pass3a_beam_row,
            subtitle="Cohere beam search width (2 to 4; ~15-25 MB transient KV cache, yields to Pass 2)",
        )
        self.btn_reset_ref_adv = QPushButton("Reset to Calibrated Defaults")
        self.btn_reset_ref_adv.setObjectName("compactPillBtn")
        self.btn_reset_ref_adv.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_ref_adv.clicked.connect(self._reset_advanced_refiner_defaults)
        adv_ref_card.add_row("Refiner Guard Defaults", self.btn_reset_ref_adv)
        self.adv_refiner_disc.body_lay.addWidget(adv_ref_card)
        mod_card.add_widget_row(self.adv_refiner_disc, pad_x=0, pad_y=0)

        self.src_lang_combo = QComboBox()
        for code, name in SOURCE_LANGUAGES:
            self.src_lang_combo.addItem(f"{name} ({code})", code)
        self._compact_combo(self.src_lang_combo, 200)
        self.src_lang_combo.setMinimumWidth(165)
        self.src_lang_combo.currentIndexChanged.connect(self._on_captions_changed)
        mod_card.add_row(
            "Spoken Source Language",
            self.src_lang_combo,
            subtitle="Used by Cohere Multi & Canary-1B Pass 2",
        )

        self.dual_sub_switch = self._new_switch(self._on_captions_changed)
        mod_card.add_row(
            "Live Translation",
            self.dual_sub_switch,
            subtitle="Translates all incoming speech into your chosen target language",
        )

        self.tgt_lang_combo = QComboBox()
        for code, name in SUBTITLE_LANGUAGES:
            self.tgt_lang_combo.addItem(f"{name} ({code})", code)
        self._compact_combo(self.tgt_lang_combo, 200)
        self.tgt_lang_combo.setMinimumWidth(165)
        self.tgt_lang_combo.currentIndexChanged.connect(self._on_captions_changed)
        mod_card.add_row("Target Language", self.tgt_lang_combo)

        self.tr_view_combo = QComboBox()
        self.tr_view_combo.addItem("Per-Turn (Original + Translation)", "per_turn")
        self.tr_view_combo.addItem("Translation Only", "translation_only")
        self.tr_view_combo.addItem("Split Docs (Translation + Original)", "split_docs")
        self.tr_view_combo.addItem("Original Only", "original")
        self._compact_combo(self.tr_view_combo, 240)
        self.tr_view_combo.setMinimumWidth(190)
        self.tr_view_combo.currentIndexChanged.connect(self._on_captions_changed)
        mod_card.add_row(
            "Translation Display View",
            self.tr_view_combo,
            subtitle="Controls how Live Capture & Transcript display translations",
        )

        self.dual_trans_combo = QComboBox()
        self.dual_trans_combo.addItem("Auto (Canary AST / Local LLM)", "auto")
        self.dual_trans_combo.addItem("Canary-1B-v2 Native Speech AST", "canary_ast")
        self.dual_trans_combo.addItem("Local / Configured LLM", "local_llm")
        self._compact_combo(self.dual_trans_combo, 220)
        self.dual_trans_combo.setMinimumWidth(175)
        self.dual_trans_combo.currentIndexChanged.connect(self._on_captions_changed)
        _, self.dual_trans_sub_lbl = mod_card.add_row(
            "Subtitle Translator",
            self.dual_trans_combo,
            subtitle="Auto uses Canary-1B AST when loaded, otherwise Analyzer LLM",
        )

        self.dual_log_switch = self._new_switch(self._on_captions_changed)
        mod_card.add_row(
            "Save Separate Translation Document",
            self.dual_log_switch,
            subtitle="Writes session.txt (Original Master) + session.<lang>.txt (Translation Doc)",
        )

        self.adv_dual_disc = IOSDisclosureSection(
            "Advanced Dual-Subtitle Timing & Context",
            "1.15s gap · 2 ctx · Vocab locks ON",
            stacked_summary=True,
        )
        adv_dual_card = IOSCard()
        self.dual_flush_gap_spin = QDoubleSpinBox()
        self.dual_flush_gap_spin.setRange(0.50, 3.00)
        self.dual_flush_gap_spin.setSingleStep(0.05)
        self.dual_flush_gap_spin.setDecimals(2)
        self.dual_flush_gap_spin.setSuffix(" s")
        self.dual_flush_gap_spin.valueChanged.connect(self._on_captions_changed)
        adv_dual_card.add_row(
            "Utterance Pause Flush Gap",
            self.dual_flush_gap_spin,
            subtitle="Pause duration emitting utterance boundaries for translation",
        )
        self.dual_context_spin = QSpinBox()
        self.dual_context_spin.setRange(0, 4)
        self.dual_context_spin.setSuffix(" lines")
        self.dual_context_spin.valueChanged.connect(self._on_captions_changed)
        adv_dual_card.add_row(
            "Rolling LLM Context Lines",
            self.dual_context_spin,
            subtitle="Read-only prior utterances supplied for LLM subtitle coherence",
        )
        self.dual_vocab_hints_switch = self._new_switch(self._on_captions_changed)
        adv_dual_card.add_row(
            "Preserve Vocab-Pack Spellings",
            self.dual_vocab_hints_switch,
            subtitle="Passes matched .vocab canonical terms during subtitle translation",
        )
        self.btn_reset_dual_adv = QPushButton("Reset to Calibrated Defaults")
        self.btn_reset_dual_adv.setObjectName("compactPillBtn")
        self.btn_reset_dual_adv.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_dual_adv.clicked.connect(self._reset_advanced_dual_defaults)
        adv_dual_card.add_row("Subtitle Tuning Defaults", self.btn_reset_dual_adv)
        self.adv_dual_disc.body_lay.addWidget(adv_dual_card)
        mod_card.add_widget_row(self.adv_dual_disc, pad_x=0, pad_y=0)
        col.addWidget(mod_card)

        # TEXT FORMATTING
        col.addWidget(make_section_header("Text Formatting"))
        fmt_card = IOSCard()
        self.sentence_switch = self._new_switch(self._on_captions_changed)
        fmt_card.add_row("Start new line after sentence (. ? !)", self.sentence_switch)
        self.fillers_switch = self._new_switch(self._on_captions_changed)
        fmt_card.add_row('Hide speech fillers ("uh", "um", "er")', self.fillers_switch)
        self.smart_fmt_switch = self._new_switch(self._on_captions_changed)
        fmt_card.add_row('Smart formatting (caps, standalone "I")', self.smart_fmt_switch)
        self.stutter_switch = self._new_switch(self._on_captions_changed)
        fmt_card.add_row("Collapse repeated stutters", self.stutter_switch)
        col.addWidget(fmt_card)

        # VOCABULARY & OVERLAY (with collapsible Audio Device & Startup per Stitch)
        col.addWidget(make_section_header("Vocabulary & Overlay"))
        sys_card = IOSCard()

        packs_wrap = QWidget()
        pl = QVBoxLayout(packs_wrap)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(6)
        p_hdr = QHBoxLayout()
        p_hdr.setContentsMargins(0, 0, 0, 0)
        p_hdr.setSpacing(6)
        p_title_col = QVBoxLayout()
        p_title_col.setContentsMargins(0, 0, 0, 0)
        p_title_col.setSpacing(1)
        p_lbl = QLabel("Vocab Packs")
        p_lbl.setObjectName("iosRowTitle")
        self.vocab_packs_sub = QLabel("0 active")
        self.vocab_packs_sub.setObjectName("iosRowSub")
        p_title_col.addWidget(p_lbl)
        p_title_col.addWidget(self.vocab_packs_sub)
        btn_import_vocab = QPushButton("Import")
        btn_import_vocab.setObjectName("compactPillBtn")
        btn_import_vocab.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_import_vocab.setToolTip("Import a community or custom .vocab file into vocab_packs/")
        btn_import_vocab.clicked.connect(self._on_import_vocab_pack)
        btn_export_vocab = QPushButton("Export")
        btn_export_vocab.setObjectName("compactPillBtn")
        btn_export_vocab.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_export_vocab.setToolTip("Export your enabled packs and custom rules as a shareable .vocab file")
        btn_export_vocab.clicked.connect(self._on_export_vocab_pack)
        p_hdr.addLayout(p_title_col, 1)
        p_hdr.addWidget(btn_import_vocab)
        p_hdr.addWidget(btn_export_vocab)
        pl.addLayout(p_hdr)

        self._vocab_pack_grid_host = QWidget()
        self._vocab_pack_grid = QGridLayout(self._vocab_pack_grid_host)
        self._vocab_pack_grid.setContentsMargins(0, 0, 0, 0)
        self._vocab_pack_grid.setHorizontalSpacing(6)
        self._vocab_pack_grid.setVerticalSpacing(6)
        self._vocab_pack_buttons: dict[str, IOSPillToggle] = {}
        self._vocab_pack_infos: list[VocabPackInfo] = []
        self._rebuild_vocab_pack_pills()
        pl.addWidget(self._vocab_pack_grid_host)
        sys_card.add_widget_row(packs_wrap)

        vocab_wrap = QWidget()
        vl = QVBoxLayout(vocab_wrap)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(6)
        v_lbl = QLabel("Custom Vocab (overrides packs)")
        v_lbl.setObjectName("iosRowTitle")
        self.vocab_edit = QPlainTextEdit()
        self.vocab_edit.setObjectName("iosMonoEdit")
        self.vocab_edit.setMaximumHeight(76)
        self.vocab_edit.setPlaceholderText("in video => NVIDIA\nantigravity => Antigravity")
        self.vocab_edit.textChanged.connect(self._on_vocab_changed)
        vl.addWidget(v_lbl)
        vl.addWidget(self.vocab_edit)
        sys_card.add_widget_row(vocab_wrap)

        self.kw_watch_switch = self._new_switch(self._on_captions_changed)
        sys_card.add_row(
            "Keyword Watch & Mention Pings",
            self.kw_watch_switch,
            subtitle="Highlight trigger words and alert on mentions",
        )
        self.kw_notify_switch = self._new_switch(self._on_captions_changed)
        sys_card.add_row("Desktop tray alert on keyword match", self.kw_notify_switch)
        self.kw_cooldown_spin = QSpinBox()
        self.kw_cooldown_spin.setRange(5, 300)
        self.kw_cooldown_spin.setSuffix(" s")
        self.kw_cooldown_spin.valueChanged.connect(self._on_captions_changed)
        sys_card.add_row("Keyword Cooldown", self.kw_cooldown_spin)

        kw_wrap = QWidget()
        kl = QVBoxLayout(kw_wrap)
        kl.setContentsMargins(0, 0, 0, 0)
        kl.setSpacing(6)
        k_lbl = QLabel("Watched Keywords (comma or newline separated)")
        k_lbl.setObjectName("iosRowTitle")
        self.kw_terms_edit = QPlainTextEdit()
        self.kw_terms_edit.setObjectName("iosMonoEdit")
        self.kw_terms_edit.setMaximumHeight(68)
        self.kw_terms_edit.setPlaceholderText("@handle, $NVDA, NVIDIA\nproject name")
        self.kw_terms_edit.textChanged.connect(self._on_keyword_terms_changed)
        kl.addWidget(k_lbl)
        kl.addWidget(self.kw_terms_edit)
        sys_card.add_widget_row(kw_wrap)

        self.visible_switch = self._new_switch(self._on_captions_changed)
        sys_card.add_row("Show overlay (Ctrl+Alt+H)", self.visible_switch)

        self.audio_sys_disc = IOSDisclosureSection(
            "Audio Device & Startup",
            "Windows Default · NVIDIA CUDA",
            stacked_summary=True,
        )
        as_card = IOSCard()
        self.device_combo = QComboBox()
        self._compact_combo(self.device_combo, 220)
        self.device_combo.setMinimumWidth(180)
        self._populate_devices()
        self.device_combo.currentIndexChanged.connect(self._on_audio_changed)
        as_card.add_row("Audio Output (WASAPI)", self.device_combo)

        self.provider_combo = QComboBox()
        self.provider_combo.addItem("GPU (NVIDIA CUDA)", "cuda")
        self.provider_combo.addItem("CPU", "cpu")
        self._compact_combo(self.provider_combo, 220)
        self.provider_combo.setMinimumWidth(180)
        self.provider_combo.currentIndexChanged.connect(self._on_audio_changed)
        as_card.add_row("Engine Provider", self.provider_combo)

        self.autostart_switch = self._new_switch(self._on_captions_changed)
        as_card.add_row("Auto-start live captions on launch", self.autostart_switch)

        self.auto_stop_switch = self._new_switch(self._on_captions_changed)
        as_card.add_row(
            "Auto-stop after inactivity",
            self.auto_stop_switch,
            subtitle="Pauses capture after continuous silence",
        )
        self.auto_stop_min_spin = QSpinBox()
        self.auto_stop_min_spin.setRange(1, 60)
        self.auto_stop_min_spin.setSuffix(" min")
        self.auto_stop_min_spin.valueChanged.connect(self._on_captions_changed)
        as_card.add_row("Idle Timeout", self.auto_stop_min_spin)

        self.auto_stop_unload_switch = self._new_switch(self._on_captions_changed)
        as_card.add_row(
            "Unload GPU on auto-stop",
            self.auto_stop_unload_switch,
            subtitle="Releases VRAM to 0 MB when idle-paused",
        )

        self.standby_remind_switch = self._new_switch(self._on_captions_changed)
        as_card.add_row(
            "Standby audio reminder",
            self.standby_remind_switch,
            subtitle="0-VRAM alert when audio resumes",
        )
        self.standby_remind_s_spin = QSpinBox()
        self.standby_remind_s_spin.setRange(5, 120)
        self.standby_remind_s_spin.setSuffix(" s")
        self.standby_remind_s_spin.valueChanged.connect(self._on_captions_changed)
        as_card.add_row("Sustained Audio", self.standby_remind_s_spin)

        self.standby_cooldown_spin = QSpinBox()
        self.standby_cooldown_spin.setRange(1, 60)
        self.standby_cooldown_spin.setSuffix(" min")
        self.standby_cooldown_spin.valueChanged.connect(self._on_captions_changed)
        as_card.add_row("Reminder Cooldown", self.standby_cooldown_spin)

        self.replay_buf_switch = self._new_switch(self._on_captions_changed)
        as_card.add_row(
            "ShadowPlay Replay Buffer (RAM)",
            self.replay_buf_switch,
            subtitle="Opt-in rolling RAM clip (~1.8 MB at 60 s, Ctrl+Alt+K)",
        )
        self.replay_buf_s_spin = QSpinBox()
        self.replay_buf_s_spin.setRange(15, 120)
        self.replay_buf_s_spin.setSuffix(" s")
        self.replay_buf_s_spin.valueChanged.connect(self._on_captions_changed)
        as_card.add_row("Replay Window", self.replay_buf_s_spin)

        self.recap_window_spin = QSpinBox()
        self.recap_window_spin.setRange(1, 30)
        self.recap_window_spin.setSuffix(" min")
        self.recap_window_spin.valueChanged.connect(self._on_captions_changed)
        as_card.add_row(
            "Catch Me Up Window",
            self.recap_window_spin,
            subtitle="Rolling recap length for Ctrl+Alt+R (uses Analyzer LLM)",
        )

        self.telemetry_switch = self._new_switch(self._on_captions_changed)
        as_card.add_row(
            "Diagnostic Telemetry (.jsonl)",
            self.telemetry_switch,
            subtitle="Logs speaker scores, Pass 2 diffs & latency to telemetry/",
        )

        self.debug_attribution_switch = self._new_switch(self._on_captions_changed)
        as_card.add_row(
            "Audit Speaker & Translation Attribution",
            self.debug_attribution_switch,
            subtitle="Correlates turn boundaries, speaker flips, translation layers & WS captions by entry_idx",
        )

        self.debug_soak_switch = self._new_switch(self._on_captions_changed)
        as_card.add_row(
            "Extended Soak Metrics (1h+ runs)",
            self.debug_soak_switch,
            subtitle="Adds 5-min queue/WS/speaker digests & 50 MB JSONL rotation (safe for multi-hour tests)",
        )

        self.ui_mode_combo = QComboBox()
        self.ui_mode_combo.addItem("Native GUI (Local)", "native_gui")
        self.ui_mode_combo.addItem("Local Web (127.0.0.1)", "local_web")
        self.ui_mode_combo.addItem("Hosted PWA (asr.eudaemon.cloud)", "hosted_pwa")
        self._compact_combo(self.ui_mode_combo, 220)
        self.ui_mode_combo.setMinimumWidth(180)
        self.ui_mode_combo.currentIndexChanged.connect(self._on_captions_changed)
        as_card.add_row(
            "Interface Mode",
            self.ui_mode_combo,
            subtitle="Native GUI always remains available in system tray",
        )

        web_btn_wrap = QWidget()
        wbl = QHBoxLayout(web_btn_wrap)
        wbl.setContentsMargins(0, 0, 0, 0)
        wbl.setSpacing(6)
        self.btn_open_web_ui = QPushButton("Open Web UI")
        self.btn_open_web_ui.setObjectName("compactPillBtn")
        self.btn_open_web_ui.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_web_ui.clicked.connect(self.ctrl.open_web_ui)
        self.btn_copy_obs_url = QPushButton("Copy OBS URL")
        self.btn_copy_obs_url.setObjectName("compactPillBtn")
        self.btn_copy_obs_url.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy_obs_url.setToolTip("Copy transparent OBS Studio Browser Source URL to clipboard")
        self.btn_copy_obs_url.clicked.connect(self.ctrl.copy_obs_url)
        self.btn_copy_web_tok = QPushButton("Copy Token")
        self.btn_copy_web_tok.setObjectName("compactPillBtn")
        self.btn_copy_web_tok.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy_web_tok.setToolTip("Copy local Web UI bearer pairing token to clipboard")
        self.btn_copy_web_tok.clicked.connect(self.ctrl.copy_web_pairing_token)
        wbl.addWidget(self.btn_open_web_ui)
        wbl.addWidget(self.btn_copy_obs_url)
        wbl.addWidget(self.btn_copy_web_tok)
        as_card.add_row("Web / PWA Bridge", web_btn_wrap)

        self.audio_sys_disc.body_lay.addWidget(as_card)
        sys_card.add_widget_row(self.audio_sys_disc, pad_x=0, pad_y=0)
        col.addWidget(sys_card)

        col.addStretch(1)
        return w

    # ------------------------------------------------------------------ Tab 3: Transcript
    def _build_transcript_tab(self) -> QWidget:
        w = QWidget()
        col = QVBoxLayout(w)
        col.setContentsMargins(16, 8, 16, 12)
        col.setSpacing(6)

        # SESSION RECORDING
        col.addWidget(make_section_header("Session Recording"))
        rec_card = IOSCard()

        rec_ctrl = QWidget()
        rc_lay = QVBoxLayout(rec_ctrl)
        rc_lay.setContentsMargins(0, 0, 0, 0)
        rc_lay.setSpacing(8)

        rec_st_row = QHBoxLayout()
        rec_st_row.setContentsMargins(0, 0, 0, 0)
        rec_st_row.setSpacing(7)
        self.log_status_dot = StatusDot(_DOT_COLORS["live"])
        self.log_status_lbl = QLabel("Logging active · 0 lines")
        self.log_status_lbl.setObjectName("iosRowTitle")
        self.log_file_lbl = QLabel("")
        self.log_file_lbl.setObjectName("iosRowSub")
        rec_st_row.addWidget(self.log_status_dot)
        rec_st_row.addWidget(self.log_status_lbl)
        rec_st_row.addStretch(1)
        rec_st_row.addWidget(self.log_file_lbl)
        rc_lay.addLayout(rec_st_row)

        rec_btn_row = QHBoxLayout()
        rec_btn_row.setContentsMargins(0, 0, 0, 0)
        rec_btn_row.setSpacing(8)
        self.btn_log_toggle = QPushButton("Stop Logging")
        self.btn_log_toggle.setObjectName("tintActionBtn")
        self.btn_log_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_log_toggle.setToolTip("Start or stop recording lines into the session transcript (does not stop live captions)")
        self.btn_log_toggle.clicked.connect(self.ctrl.toggle_logging)
        self.btn_save_as = QPushButton("Save As...")
        self.btn_save_as.setObjectName("tintActionBtn")
        self.btn_save_as.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save_as.setToolTip("Save transcript with a custom filename without pausing captions")
        self.btn_save_as.clicked.connect(lambda: self.ctrl.prompt_save_transcript("save_as"))
        self.btn_analyze = QPushButton("Analyze...")
        self.btn_analyze.setObjectName("tintActionBtn")
        self.btn_analyze.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_analyze.setToolTip("Summarize, slice by timestamps, compare speakers, agreements & disagreements")
        self.btn_analyze.clicked.connect(lambda: self.ctrl.open_transcript_analyzer("manual"))
        rec_btn_row.addWidget(self.btn_log_toggle, 1)
        rec_btn_row.addWidget(self.btn_save_as)
        rec_btn_row.addWidget(self.btn_analyze)
        rc_lay.addLayout(rec_btn_row)
        rec_card.add_widget_row(rec_ctrl)

        self.autosave_switch = self._new_switch(self._on_transcript_cfg_changed)
        rec_card.add_row("Auto-save every new session (.txt)", self.autosave_switch)

        self.auto_analyze_switch = self._new_switch(self._on_transcript_cfg_changed)
        rec_card.add_row(
            "Auto-open Analyzer on Stop / Pause",
            self.auto_analyze_switch,
            subtitle="Opt-in: opens summary panel after recording ends",
        )

        dir_wrap = QWidget()
        dl = QHBoxLayout(dir_wrap)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(6)
        self.dir_edit = QLineEdit()
        self.dir_edit.setPlaceholderText(str(self.ctrl.transcript.default_dir))
        self.dir_edit.editingFinished.connect(self._on_transcript_cfg_changed)
        btn_browse = QPushButton("Browse...")
        btn_browse.setObjectName("compactPillBtn")
        btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_browse.clicked.connect(self._browse_transcript_dir)
        btn_open = QPushButton("Open")
        btn_open.setObjectName("compactPillBtn")
        btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_open.setToolTip("Open transcripts folder in Explorer")
        btn_open.clicked.connect(self.ctrl.open_transcripts_folder)
        dl.addWidget(self.dir_edit, 1)
        dl.addWidget(btn_browse)
        dl.addWidget(btn_open)
        rec_card.add_widget_row(dir_wrap)
        col.addWidget(rec_card)

        # SPEAKERS & VOICEPRINTS
        col.addWidget(make_section_header("Speakers & Voiceprints"))
        vp_card = IOSCard()

        ren_wrap = QWidget()
        rl = QVBoxLayout(ren_wrap)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(8)
        ren_top = QHBoxLayout()
        ren_top.setContentsMargins(0, 0, 0, 0)
        ren_top.setSpacing(6)
        self.speaker_combo = QComboBox()
        self.speaker_combo.setMinimumWidth(110)
        self.speaker_combo.currentIndexChanged.connect(self._refresh_merge_targets)
        btn_rename = QPushButton("Rename")
        btn_rename.setObjectName("tintActionBtn")
        btn_rename.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_rename.clicked.connect(self._on_rename_speaker)
        btn_save_vp = QPushButton("Save Voiceprint")
        btn_save_vp.setObjectName("compactPillBtn")
        btn_save_vp.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_save_vp.clicked.connect(self._on_save_voiceprint)
        ren_top.addWidget(self.speaker_combo, 1)
        ren_top.addWidget(btn_rename)
        ren_top.addWidget(btn_save_vp)

        self.rename_edit = QLineEdit()
        self.rename_edit.setPlaceholderText("Rename speaker (same name merges)")
        self.rename_edit.returnPressed.connect(self._on_rename_speaker)

        merge_row = QHBoxLayout()
        merge_row.setContentsMargins(0, 0, 0, 0)
        merge_row.setSpacing(6)
        mg_lbl = QLabel("Merge into")
        mg_lbl.setObjectName("iosRowSub")
        self.merge_target_combo = QComboBox()
        self.merge_target_combo.setMinimumWidth(110)
        self.btn_merge_sp = QPushButton("Merge")
        self.btn_merge_sp.setObjectName("tintActionBtn")
        self.btn_merge_sp.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_merge_sp.setToolTip(
            "Combine both voices into one profile (improves future detection and relabels log)"
        )
        self.btn_merge_sp.clicked.connect(self._on_merge_speakers)
        merge_row.addWidget(mg_lbl)
        merge_row.addWidget(self.merge_target_combo, 1)
        merge_row.addWidget(self.btn_merge_sp)

        rl.addLayout(ren_top)
        rl.addWidget(self.rename_edit)
        rl.addLayout(merge_row)
        vp_card.add_widget_row(ren_wrap)

        saved_wrap = QWidget()
        sl = QHBoxLayout(saved_wrap)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(6)
        sv_lbl = QLabel("Saved")
        sv_lbl.setObjectName("iosRowTitle")
        self.saved_vp_combo = QComboBox()
        btn_del_vp = QPushButton("Delete")
        btn_del_vp.setObjectName("compactPillBtn")
        btn_del_vp.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_del_vp.setToolTip("Delete selected saved voiceprint")
        btn_del_vp.clicked.connect(self._on_delete_voiceprint)
        btn_reset_sp2 = QPushButton("Reset Session")
        btn_reset_sp2.setObjectName("compactPillBtn")
        btn_reset_sp2.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_reset_sp2.clicked.connect(self.ctrl.reset_speakers)
        sl.addWidget(sv_lbl)
        sl.addWidget(self.saved_vp_combo, 1)
        sl.addWidget(btn_del_vp)
        sl.addWidget(btn_reset_sp2)
        vp_card.add_widget_row(saved_wrap)
        col.addWidget(vp_card)

        # Collapsible SPEAKER DETECTION card (Moved to Transcript tab per Stitch redesign)
        sp_outer_card = IOSCard()
        self.sp_detect_disc = IOSDisclosureSection(
            "Speaker Detection",
            "ReDimNet2+ · Match 0.52 · Max 12",
            stacked_summary=True,
        )
        sp_card = IOSCard()
        self.sp_enable_switch = self._new_switch(self._on_speaker_changed)
        sp_card.add_row("Enable local Speaker ID", self.sp_enable_switch)

        self.sp_model_combo = QComboBox()
        self.sp_model_combo.addItem("ReDimNet2+ (GPU, X Spaces default)", "redimnet2_plus")
        self.sp_model_combo.addItem("ReDimNet2-B6 (GPU, studio)", "redimnet2_b6")
        self.sp_model_combo.addItem("ResNet293-LM (GPU, classic)", "resnet293")
        self.sp_model_combo.addItem("CAM++ (CPU, lightest)", "campplus")
        self.sp_model_combo.currentIndexChanged.connect(self._on_audio_changed)
        sp_card.add_row("Speaker Model", self.sp_model_combo)

        sp_pills = QWidget()
        spp_lay = QHBoxLayout(sp_pills)
        spp_lay.setContentsMargins(0, 0, 0, 0)
        spp_lay.setSpacing(6)
        self.sp_vad_btn = IOSPillToggle("Silero VAD", tint=True)
        self.sp_overlay_btn = IOSPillToggle("Show on overlay", tint=True)
        self.sp_colors_btn = IOSPillToggle("Color-code", tint=True)
        for btn in (self.sp_vad_btn, self.sp_overlay_btn, self.sp_colors_btn):
            btn.toggled.connect(self._on_speaker_changed)
            spp_lay.addWidget(btn, 1)
        sp_card.add_widget_row(sp_pills)

        self.sp_thresh_slider = QSlider(Qt.Orientation.Horizontal)
        self.sp_thresh_slider.setRange(35, 80)
        self.sp_thresh_slider.valueChanged.connect(self._on_speaker_changed)
        self.sp_thresh_lbl = QLabel("0.52")
        sp_card.add_slider_row("Speaker Match", self.sp_thresh_lbl, self.sp_thresh_slider)

        sp_max_wrap = QWidget()
        sm_lay = QHBoxLayout(sp_max_wrap)
        sm_lay.setContentsMargins(0, 0, 0, 0)
        sm_lay.setSpacing(6)
        self.sp_max_spin = QSpinBox()
        self.sp_max_spin.setRange(2, 50)
        self.sp_max_spin.valueChanged.connect(self._on_speaker_changed)
        btn_reset_sp = QPushButton("Reset Session Speakers")
        btn_reset_sp.setObjectName("compactPillBtn")
        btn_reset_sp.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_reset_sp.clicked.connect(self.ctrl.reset_speakers)
        sm_lay.addWidget(self.sp_max_spin)
        sm_lay.addWidget(btn_reset_sp)
        sp_card.add_row("Max Speakers", sp_max_wrap)

        self.adv_speaker_disc = IOSDisclosureSection(
            "Advanced Diarization & Calibration",
            "AS-Norm ON · 120ms collar · 0.45s turn",
            stacked_summary=True,
        )
        adv_sp_card = IOSCard()
        self.sp_asnorm_switch = self._new_switch(self._on_speaker_changed)
        adv_sp_card.add_row(
            "Adaptive Score Normalization (AS-Norm)",
            self.sp_asnorm_switch,
            subtitle="Top-K cohort calibration across mixed mics when local cohort exists",
        )
        self.sp_ambig_spin = QDoubleSpinBox()
        self.sp_ambig_spin.setRange(0.000, 0.250)
        self.sp_ambig_spin.setSingleStep(0.005)
        self.sp_ambig_spin.setDecimals(3)
        self.sp_ambig_spin.valueChanged.connect(self._on_speaker_changed)
        adv_sp_card.add_row(
            "Top-1 / Top-2 Ambiguity Margin",
            self.sp_ambig_spin,
            subtitle="Holds centroid updates when two speakers score nearly equal",
        )
        self.sp_enroll_qual_spin = QDoubleSpinBox()
        self.sp_enroll_qual_spin.setRange(0.20, 0.95)
        self.sp_enroll_qual_spin.setSingleStep(0.02)
        self.sp_enroll_qual_spin.setDecimals(2)
        self.sp_enroll_qual_spin.valueChanged.connect(self._on_speaker_changed)
        adv_sp_card.add_row(
            "Min Enrollment Quality",
            self.sp_enroll_qual_spin,
            subtitle="SNR cleanliness floor required before updating speaker centroids",
        )
        self.sp_collar_spin = QSpinBox()
        self.sp_collar_spin.setRange(0, 400)
        self.sp_collar_spin.setSingleStep(10)
        self.sp_collar_spin.setSuffix(" ms")
        self.sp_collar_spin.valueChanged.connect(self._on_speaker_changed)
        adv_sp_card.add_row(
            "Segmentation Collar Smoothing",
            self.sp_collar_spin,
            subtitle="Temporal collar smoothing across pyannote speaker masks",
        )
        self.sp_min_turn_spin = QDoubleSpinBox()
        self.sp_min_turn_spin.setRange(0.20, 2.00)
        self.sp_min_turn_spin.setSingleStep(0.05)
        self.sp_min_turn_spin.setDecimals(2)
        self.sp_min_turn_spin.setSuffix(" s")
        self.sp_min_turn_spin.valueChanged.connect(self._on_speaker_changed)
        adv_sp_card.add_row(
            "Min Turn Switch Duration",
            self.sp_min_turn_spin,
            subtitle="Contiguous clean speech required before committing a speaker switch",
        )
        self.sp_strict_cuda_switch = self._new_switch(self._on_speaker_changed)
        adv_sp_card.add_row(
            "Strict CUDA Fail-Closed Guard",
            self.sp_strict_cuda_switch,
            subtitle="Prevents silent CPU speaker fallback when provider is CUDA",
        )
        self.btn_reset_sp_adv = QPushButton("Reset to Calibrated Defaults")
        self.btn_reset_sp_adv.setObjectName("compactPillBtn")
        self.btn_reset_sp_adv.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_sp_adv.clicked.connect(self._reset_advanced_speaker_defaults)
        adv_sp_card.add_row("Diarization Defaults", self.btn_reset_sp_adv)
        self.adv_speaker_disc.body_lay.addWidget(adv_sp_card)
        sp_card.add_widget_row(self.adv_speaker_disc, pad_x=0, pad_y=0)

        self.sp_detect_disc.body_lay.addWidget(sp_card)
        sp_outer_card.add_widget_row(self.sp_detect_disc, pad_x=0, pad_y=0)
        col.addWidget(sp_outer_card)

        # LIVE LOG header + inline action bar
        log_hdr = QHBoxLayout()
        log_hdr.setContentsMargins(2, 8, 2, 2)
        log_hdr.setSpacing(6)
        log_lbl = make_section_header("Live Log")
        log_lbl.setContentsMargins(0, 0, 0, 0)
        self.btn_jump_latest = QPushButton("Jump to Latest")
        self.btn_jump_latest.setObjectName("tintActionBtn")
        self.btn_jump_latest.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_jump_latest.clicked.connect(self._jump_to_latest)
        self.btn_jump_latest.setVisible(False)
        self.copy_lines_spin = QSpinBox()
        self.copy_lines_spin.setRange(1, 200)
        self.copy_lines_spin.setPrefix("Last ")
        self.copy_lines_spin.setSuffix(" lines")
        self.copy_lines_spin.valueChanged.connect(self._on_transcript_cfg_changed)
        btn_copy = QPushButton("Copy Recent")
        btn_copy.setObjectName("compactPrimaryBtn")
        btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_copy.setToolTip("Copy recent lines (Ctrl+Alt+C)")
        btn_copy.clicked.connect(self.ctrl.copy_recent_transcript)
        btn_clear = QPushButton("Clear")
        btn_clear.setObjectName("compactPillBtn")
        btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_clear.clicked.connect(self.ctrl.clear_transcript)
        log_hdr.addWidget(log_lbl)
        log_hdr.addWidget(self.btn_jump_latest)
        log_hdr.addStretch(1)
        log_hdr.addWidget(self.copy_lines_spin)
        log_hdr.addWidget(btn_copy)
        log_hdr.addWidget(btn_clear)
        col.addLayout(log_hdr)

        # Compact Live Log search & speaker filter bar
        filter_row = QHBoxLayout()
        filter_row.setContentsMargins(0, 0, 0, 2)
        filter_row.setSpacing(6)
        self._pre_filter_follow_log: bool | None = None
        self._log_search_timer = QTimer(self)
        self._log_search_timer.setSingleShot(True)
        self._log_search_timer.setInterval(80)
        self._log_search_timer.timeout.connect(self._on_log_search_debounced)
        self.log_search_edit = QLineEdit()
        self.log_search_edit.setPlaceholderText("Search session log (Ctrl+F)...")
        self.log_search_edit.setClearButtonEnabled(True)
        self.log_search_edit.installEventFilter(self)
        self.log_search_edit.textChanged.connect(lambda _t: self._log_search_timer.start())
        self.log_speaker_filter = QComboBox()
        self.log_speaker_filter.addItem("All Speakers", "")
        self._compact_combo(self.log_speaker_filter, 155)
        self.log_speaker_filter.currentIndexChanged.connect(self._on_log_search_debounced)
        filter_row.addWidget(self.log_search_edit, 1)
        filter_row.addWidget(self.log_speaker_filter)
        col.addLayout(filter_row)

        # Inline match navigation & Context/Filter mode bar (shown when searching)
        self.log_search_nav = QWidget()
        nav_row = QHBoxLayout(self.log_search_nav)
        nav_row.setContentsMargins(2, 0, 2, 2)
        nav_row.setSpacing(6)
        self.log_match_lbl = QLabel("0 / 0")
        self.log_match_lbl.setObjectName("iosRowSub")
        self.btn_log_prev = QPushButton("Prev")
        self.btn_log_prev.setObjectName("compactPillBtn")
        self.btn_log_prev.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_log_prev.setToolTip("Previous match (Shift+Enter / Shift+F3)")
        self.btn_log_prev.clicked.connect(lambda: self._step_log_match(-1))
        self.btn_log_next = QPushButton("Next")
        self.btn_log_next.setObjectName("compactPillBtn")
        self.btn_log_next.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_log_next.setToolTip("Next match (Enter / F3)")
        self.btn_log_next.clicked.connect(lambda: self._step_log_match(+1))
        self.btn_log_filter_mode = IOSPillToggle("Filter Only", tint=True)
        self.btn_log_filter_mode.setToolTip(
            "Off = Context mode (full surrounding turns with highlights). On = Filter matching lines only."
        )
        self.btn_log_filter_mode.toggled.connect(lambda _c: self.sync_transcript_view(scroll_to_active=True))
        nav_row.addWidget(self.log_match_lbl)
        nav_row.addWidget(self.btn_log_prev)
        nav_row.addWidget(self.btn_log_next)
        nav_row.addStretch(1)
        nav_row.addWidget(self.btn_log_filter_mode)
        self.log_search_nav.setVisible(False)
        col.addWidget(self.log_search_nav)

        self.transcript_view = QTextEdit()
        self.transcript_view.setObjectName("iosLiveLog")
        self.transcript_view.setReadOnly(True)
        self.transcript_view.setMinimumHeight(200)
        self.transcript_view.setPlaceholderText("Live session transcript lines will appear here...")
        sb = self.transcript_view.verticalScrollBar()
        sb.actionTriggered.connect(self._on_log_user_action)
        sb.sliderMoved.connect(self._on_log_slider_moved)
        sb.rangeChanged.connect(self._on_log_range_changed)
        col.addWidget(self.transcript_view, 1)
        return w

    # ------------------------------------------------------------------ Helpers & Live Updates
    def _ensure_content_fits(self) -> None:
        """Guarantee minimum/current width fits all tabs after QSS polish and DPI scaling."""
        self.ensurePolished()
        needed_w = 548
        for idx in range(self.stack.count()):
            tab = self.stack.widget(idx)
            if isinstance(tab, QScrollArea):
                inner = tab.widget()
                if inner is not None:
                    inner.ensurePolished()
                    if inner.layout() is not None:
                        inner.layout().activate()
                    sb_w = max(12, tab.verticalScrollBar().sizeHint().width())
                    needed_w = max(needed_w, inner.minimumSizeHint().width() + sb_w + 16)
            elif tab is not None:
                tab.ensurePolished()
                if tab.layout() is not None:
                    tab.layout().activate()
                needed_w = max(needed_w, tab.minimumSizeHint().width() + 16)
        if self.minimumWidth() < needed_w:
            self.setMinimumWidth(needed_w)
        target_w = max(self.width(), needed_w + 12 if not self._did_initial_fit else needed_w)
        target_h = self.height()
        scr = self.screen()
        if scr is not None:
            avail = scr.availableGeometry()
            target_w = min(target_w, max(needed_w, avail.width() - 40))
            if not self._did_initial_fit:
                target_h = min(max(target_h, 880), max(640, avail.height() - 80))
        if target_w != self.width() or target_h != self.height():
            self.resize(target_w, target_h)
        self._did_initial_fit = True

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._ensure_content_fits()
        if self._transcript_dirty and self.stack.currentIndex() == 2:
            self._transcript_dirty = False
            self.sync_transcript_view()
        elif self._follow_log:
            self._scroll_timer.start()

    def _stop_transient_timers(self) -> None:
        if self._log_sync_timer.isActive():
            self._log_sync_timer.stop()
            self._transcript_dirty = True
        if self._scroll_timer.isActive():
            self._scroll_timer.stop()
        if hasattr(self, "_log_search_timer") and self._log_search_timer.isActive():
            self._log_search_timer.stop()
            self._transcript_dirty = True

    def hideEvent(self, event) -> None:
        self._stop_transient_timers()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self._stop_transient_timers()
        super().closeEvent(event)

    def _on_tab_changed(self, idx: int, _data=None) -> None:
        self.stack.setCurrentIndex(idx)
        if idx == 2:
            if self._transcript_dirty:
                self._transcript_dirty = False
                self.sync_transcript_view()
            elif self._follow_log:
                self._scroll_timer.start()

    def apply_theme(self, theme: str) -> None:
        pal = get_palette(theme)
        self.btn_theme.setText(theme)
        for sw in self._switches:
            sw.set_theme_colors(pal["primary"], pal["surface_highest"], pal["border_strong"])
        for tile in getattr(self, "_quick_tiles", ()):
            tile.set_theme_color(pal["text"])
        running = self.ctrl.worker.running
        self.btn_toggle.setIcon(
            make_vector_icon("pause_circle" if running else "play_circle", "#FFFFFF", size=16)
        )
        self.btn_toggle.setIconSize(QSize(16, 16))
        self._rendered_theme = ""
        if self.isVisible() and self.stack.currentIndex() == 2:
            self.sync_transcript_view()
        else:
            self._transcript_dirty = True
        if self.isVisible():
            self._ensure_content_fits()

    def set_status(self, state: str, detail: str) -> None:
        self.status_dot.set_color(_DOT_COLORS.get(state, _DOT_COLORS["off"]))
        if state == "live":
            self.status_title.setText("Listening")
        elif state == "loading":
            self.status_title.setText("Loading")
        elif state == "error":
            self.status_title.setText("Error")
        else:
            self.status_title.setText("Paused")

        # Extract device + full tooltip + compact Stitch badge ("80ms" or "0 VRAM")
        device_txt = detail
        full_badge = ""
        cfg = self.ctrl.cfg
        step_ms = int(cfg.step_chunks) * 80
        compact_badge = f"{step_ms}ms"
        if detail.startswith("Listening: "):
            rest = detail[len("Listening: "):]
            if rest.endswith(")") and " (" in rest:
                idx = rest.rfind(" (")
                device_txt = rest[:idx].strip()
                full_badge = rest[idx + 2 : -1].replace(" + ", " · ").strip()
            else:
                device_txt = rest
        elif state in ("off", "loading", "error"):
            if detail.startswith("GPU Unloaded"):
                full_badge = "GPU Standby · 0 VRAM"
                compact_badge = "0 VRAM"
            else:
                look_ms = 80 if int(cfg.right_frames) < 12 else 160
                sp_part = ""
                if cfg.speaker_id_enabled:
                    sp = SpeakerDiarizer.short_model_tag(cfg.speaker_model)
                    sp_part = f" · {sp}"
                full_badge = f"GPU {step_ms}ms+{look_ms}ms{sp_part}" if cfg.provider == "cuda" else f"CPU {step_ms}ms{sp_part}"

        self.status_badge.setText(compact_badge)
        self.status_badge.setToolTip(full_badge or compact_badge)
        if len(device_txt) > 48:
            device_txt = device_txt[:45] + "..."
        self.device_sub.setText(device_txt)

    def _populate_devices(self) -> None:
        self.device_combo.clear()
        self.device_combo.addItem("Windows Default (auto)", "")
        for name in self.ctrl.list_loopback_names():
            self.device_combo.addItem(name, name)

    def refresh_speakers(self) -> None:
        prev_id = self.speaker_combo.currentData()
        self.speaker_combo.blockSignals(True)
        try:
            self.speaker_combo.clear()
            speakers = self.ctrl.diarizer.list_speakers()
            if not speakers:
                self.speaker_combo.addItem("(No speakers yet)", "")
            else:
                for sp_id, label in speakers:
                    text = f"{sp_id} ({label})" if label != sp_id else sp_id
                    self.speaker_combo.addItem(text, sp_id)
                if prev_id:
                    idx = self.speaker_combo.findData(prev_id)
                    if idx >= 0:
                        self.speaker_combo.setCurrentIndex(idx)
        finally:
            self.speaker_combo.blockSignals(False)

        self._refresh_merge_targets()

        self.saved_vp_combo.clear()
        saved = self.ctrl.diarizer.list_saved_voiceprints()
        if not saved:
            self.saved_vp_combo.addItem("(None saved)", "")
        else:
            for name in saved:
                self.saved_vp_combo.addItem(name, name)

    def _refresh_merge_targets(self) -> None:
        src_id = str(self.speaker_combo.currentData() or "")
        self.merge_target_combo.clear()
        if not src_id:
            self.merge_target_combo.addItem("(Need 2+ speakers)", "")
            self.btn_merge_sp.setEnabled(False)
            return

        if hasattr(self.ctrl.diarizer, "rank_merge_targets"):
            ranked = self.ctrl.diarizer.rank_merge_targets(src_id)
        else:
            ranked = [
                (sp_id, label, -1.0, False)
                for sp_id, label in self.ctrl.diarizer.list_speakers()
                if sp_id != src_id
            ]

        if not ranked:
            self.merge_target_combo.addItem("(Need 2+ speakers)", "")
            self.btn_merge_sp.setEnabled(False)
            return

        for sp_id, label, sim, is_unseen_saved in ranked:
            if is_unseen_saved:
                base = f"{label} (saved)"
            else:
                base = f"{sp_id} ({label})" if label != sp_id else sp_id
            text = f"{base} · {int(round(sim * 100))}%" if sim >= 0.0 else base
            self.merge_target_combo.addItem(text, sp_id)
        self.merge_target_combo.setCurrentIndex(0)
        self.btn_merge_sp.setEnabled(True)

    def _format_log_line_spans_html(self, line: str) -> str:
        pal = get_palette(self.ctrl.cfg.ui_theme)
        is_light = self.ctrl.cfg.ui_theme == "Light"
        sp_key = extract_log_speaker(line)
        sp_hex = pal["primary"] if is_light else (QColor(speaker_color(sp_key)).name() if sp_key else pal["text"])
        custom_tx = self.ctrl.cfg.transcript_text_color
        tx_hex = QColor(custom_tx).name() if custom_tx and QColor(custom_tx).isValid() else pal["text"]
        return render_log_line_spans_html(
            line,
            muted_color=pal["text_muted"],
            speaker_color_hex=sp_hex,
            text_color=tx_hex,
        )

    def _scroll_to_log_row(self, row_idx: int) -> None:
        doc = self.transcript_view.document()
        block = doc.findBlockByNumber(row_idx)
        if not block.isValid():
            return
        cur = QTextCursor(block)
        self.transcript_view.setTextCursor(cur)
        self.transcript_view.ensureCursorVisible()
        rect = self.transcript_view.cursorRect(cur)
        sb = self.transcript_view.verticalScrollBar()
        vp_h = max(1, self.transcript_view.viewport().height())
        delta_y = rect.center().y() - (vp_h // 2)
        sb.setValue(max(sb.minimum(), min(sb.maximum(), sb.value() + delta_y)))

    def _apply_search_extra_selections(
        self,
        display_pairs: list[tuple[int, str]],
        query: str,
        active_entry_idx: int,
        active_local_occ: int,
    ) -> None:
        """Paint search and Keyword Watch highlights natively via QTextEdit.setExtraSelections (zero setHtml rebuild)."""
        q = query.strip()
        kw_matcher = self.ctrl.get_keyword_matcher() if hasattr(self.ctrl, "get_keyword_matcher") else None
        if (not q and not kw_matcher) or not display_pairs:
            self.transcript_view.setExtraSelections([])
            return
        is_light = self.ctrl.cfg.ui_theme == "Light"
        match_fmt = QTextCharFormat()
        match_fmt.setBackground(QColor("#FCE99F" if is_light else "#5E4B18"))
        match_fmt.setForeground(QColor("#1C1C1E" if is_light else "#FFF3C4"))
        match_fmt.setFontWeight(QFont.Weight.DemiBold)

        active_fmt = QTextCharFormat()
        active_fmt.setBackground(QColor("#FF9500" if is_light else "#F5B82E"))
        active_fmt.setForeground(QColor("#FFFFFF" if is_light else "#111318"))
        active_fmt.setFontWeight(QFont.Weight.Bold)

        kw_fmt = QTextCharFormat()
        kw_fmt.setBackground(QColor("#CCFBF1" if is_light else "#113C4A"))
        kw_fmt.setForeground(QColor("#0F766E" if is_light else "#7EE7FC"))
        kw_fmt.setFontWeight(QFont.Weight.DemiBold)

        all_hits: list[tuple[int, str, int, int]] = []
        active_pos = -1
        for row_i, (ei, ln) in enumerate(display_pairs):
            search_spans = find_match_spans(ln, q) if q else ()
            for local_i, (s, e) in enumerate(search_spans):
                is_act = (ei == active_entry_idx) and (local_i == active_local_occ)
                if is_act:
                    active_pos = len(all_hits)
                all_hits.append((row_i, "active" if is_act else "search", s, e))
            if kw_matcher:
                _kw_terms, kw_spans = kw_matcher.find_matches(ln, body_only=True)
                for ks, ke in kw_spans:
                    if any(not (ke <= ss or ks >= se) for ss, se in search_spans):
                        continue
                    all_hits.append((row_i, "kw", ks, ke))

        cap = self._max_extra_selections
        if len(all_hits) > cap:
            center = active_pos if active_pos >= 0 else max(0, len(all_hits) - (cap // 2))
            hi = min(len(all_hits), max(cap, center + (cap // 2)))
            lo = max(0, hi - cap)
            all_hits = all_hits[lo:hi]

        doc = self.transcript_view.document()
        sels: list[QTextEdit.ExtraSelection] = []
        for row_i, kind, s, e in all_hits:
            blk = doc.findBlockByNumber(row_i)
            if not blk.isValid():
                continue
            base = blk.position()
            blk_len = max(0, blk.length() - 1)
            s_clamped = min(s, blk_len)
            e_clamped = min(e, blk_len)
            if e_clamped <= s_clamped:
                continue
            cur = QTextCursor(blk)
            cur.setPosition(base + s_clamped)
            cur.setPosition(base + e_clamped, QTextCursor.MoveMode.KeepAnchor)
            es = QTextEdit.ExtraSelection()
            es.cursor = cur
            es.format = active_fmt if kind == "active" else (match_fmt if kind == "search" else kw_fmt)
            sels.append(es)
        self.transcript_view.setExtraSelections(sels)

    def _apply_log_lines_to_document(self, new_lines: list[str]) -> bool:
        """Update transcript_view incrementally when only tail lines changed; fall back to setHtml."""
        cur_theme = f"{self.ctrl.cfg.ui_theme}|{self.ctrl.cfg.transcript_text_color}"
        if not new_lines:
            changed = bool(self._rendered_lines) or self.transcript_view.document().characterCount() > 1
            if changed:
                self.transcript_view.clear()
            self._rendered_lines = []
            self._rendered_theme = cur_theme
            self._rendered_log_count = 0
            return changed

        if self._rendered_theme == cur_theme and new_lines == self._rendered_lines:
            return False

        # Fast path: surgical tail diff when theme matches and existing document shares a long prefix
        if self._rendered_theme == cur_theme and self._rendered_lines:
            old_lines = self._rendered_lines
            old_n = len(old_lines)
            new_n = len(new_lines)
            doc = self.transcript_view.document()
            if doc.blockCount() == old_n:
                max_shift = min(8, old_n)
                first_new = new_lines[0]
                for shift in range(max_shift):
                    if old_lines[shift] != first_new:
                        continue
                    rem_old = old_n - shift
                    limit = min(rem_old, new_n)
                    common = 0
                    while common < limit and old_lines[shift + common] == new_lines[common]:
                        common += 1
                    tail_old = rem_old - common
                    tail_new = new_n - common
                    if common >= 8 and tail_old <= 16 and tail_new <= 16:
                        blk_fmt = QTextBlockFormat()
                        blk_fmt.setBottomMargin(6.0)
                        cur = QTextCursor(doc)
                        cur.beginEditBlock()
                        try:
                            if shift > 0:
                                blk_shift = doc.findBlockByNumber(shift)
                                cur.setPosition(0)
                                cur.setPosition(blk_shift.position(), QTextCursor.MoveMode.KeepAnchor)
                                cur.removeSelectedText()
                            if tail_old > 0:
                                blk_start = doc.findBlockByNumber(common)
                                if tail_new > 0:
                                    cur.setPosition(blk_start.position())
                                    cur.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
                                    cur.removeSelectedText()
                                    cur.setBlockFormat(blk_fmt)
                                    cur.insertHtml(self._format_log_line_spans_html(new_lines[common]))
                                    for ln in new_lines[common + 1 :]:
                                        cur.insertBlock(blk_fmt)
                                        cur.insertHtml(self._format_log_line_spans_html(ln))
                                else:
                                    cur.setPosition(blk_start.position() - 1)
                                    cur.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
                                    cur.removeSelectedText()
                            elif tail_new > 0:
                                cur.movePosition(QTextCursor.MoveOperation.End)
                                for ln in new_lines[common:]:
                                    cur.insertBlock(blk_fmt)
                                    cur.insertHtml(self._format_log_line_spans_html(ln))
                        finally:
                            cur.endEditBlock()
                        if doc.blockCount() == new_n:
                            self._rendered_lines = list(new_lines)
                            self._rendered_log_count = new_n
                            return True
                        break

        # Full render fallback (initial populate, theme switch, Filter Only toggle, or large jump)
        body = "".join(
            f'<div style="margin-bottom:6px;">{self._format_log_line_spans_html(ln)}</div>'
            for ln in new_lines
        )
        self.transcript_view.setHtml(body)
        self._rendered_lines = list(new_lines)
        self._rendered_theme = cur_theme
        self._rendered_log_count = len(new_lines)
        return True

    def schedule_transcript_sync(self) -> None:
        """Coalesce high-frequency live transcript updates and defer when Transcript tab is hidden."""
        if not self.isVisible() or self.stack.currentIndex() != 2:
            self._transcript_dirty = True
            return
        if not self._log_sync_timer.isActive():
            self._log_sync_timer.start()

    def _on_scheduled_transcript_sync(self) -> None:
        if not self.isVisible() or self.stack.currentIndex() != 2:
            self._transcript_dirty = True
            return
        self.sync_transcript_view(scroll_to_active=False)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is getattr(self, "log_search_edit", None) and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                if self._log_search_timer.isActive():
                    self._log_search_timer.stop()
                    self._on_log_search_debounced()
                else:
                    step = -1 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 1
                    self._step_log_match(step)
                return True
            if key == Qt.Key.Key_Escape:
                if self.log_search_edit.text():
                    self.log_search_edit.clear()
                    self._log_search_timer.stop()
                    self._on_log_search_debounced()
                    return True
        return super().eventFilter(obj, event)

    def _focus_log_search(self) -> None:
        if self.stack.currentIndex() != 2:
            self.seg_tabs.set_current_index(2, emit=True)
        self.log_search_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.log_search_edit.selectAll()

    def _on_log_search_debounced(self) -> None:
        self.sync_transcript_view(scroll_to_active=True)

    def _step_log_match(self, delta: int) -> None:
        if self.stack.currentIndex() != 2:
            return
        query = self.log_search_edit.text().strip()
        if not query:
            return
        if self._log_search_timer.isActive():
            self._log_search_timer.stop()
            self.sync_transcript_view(scroll_to_active=False)
        n = len(self._search_hits)
        if n == 0:
            return
        if self._active_match_idx < 0:
            self._active_match_idx = 0 if delta >= 0 else n - 1
        else:
            self._active_match_idx = (self._active_match_idx + delta) % n
        active_entry_idx, active_local_occ = self._search_hits[self._active_match_idx]
        # Zero-setHtml fast path when active match is already inside the rendered document window
        if active_entry_idx in self._rendered_row_by_entry and self._rendered_display_pairs:
            self.log_match_lbl.setText(f"{self._active_match_idx + 1} / {n}")
            self._programmatic_scroll = True
            try:
                self._apply_search_extra_selections(
                    self._rendered_display_pairs,
                    query,
                    active_entry_idx,
                    active_local_occ,
                )
                self._scroll_to_log_row(self._rendered_row_by_entry[active_entry_idx])
            finally:
                self._programmatic_scroll = False
            return
        self.sync_transcript_view(scroll_to_active=True)

    def _on_log_user_action(self, _action: int) -> None:
        if self._programmatic_scroll:
            return
        sb = self.transcript_view.verticalScrollBar()
        at_bottom = sb.sliderPosition() >= sb.maximum() - 12
        self._follow_log = at_bottom
        has_q = bool(self.log_search_edit.text().strip())
        self.btn_jump_latest.setVisible((not has_q) and (not at_bottom) and self._rendered_log_count > 0)
        QTimer.singleShot(0, self._sync_follow_from_scrollbar)

    def _on_log_slider_moved(self, pos: int) -> None:
        if self._programmatic_scroll:
            return
        sb = self.transcript_view.verticalScrollBar()
        at_bottom = pos >= sb.maximum() - 12
        self._follow_log = at_bottom
        has_q = bool(self.log_search_edit.text().strip())
        self.btn_jump_latest.setVisible((not has_q) and (not at_bottom) and self._rendered_log_count > 0)

    def _sync_follow_from_scrollbar(self) -> None:
        if self._programmatic_scroll:
            return
        sb = self.transcript_view.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 12
        self._follow_log = at_bottom
        has_q = bool(self.log_search_edit.text().strip())
        self.btn_jump_latest.setVisible((not has_q) and (not at_bottom) and self._rendered_log_count > 0)

    def _on_log_range_changed(self, _min_v: int, _max_v: int) -> None:
        if self._follow_log:
            self._scroll_log_to_bottom()

    def _scroll_log_to_bottom(self) -> None:
        sb = self.transcript_view.verticalScrollBar()
        self._programmatic_scroll = True
        try:
            sb.setValue(sb.maximum())
        finally:
            self._programmatic_scroll = False
        self.btn_jump_latest.setVisible(False)

    def _jump_to_latest(self) -> None:
        self._follow_log = True
        self._scroll_log_to_bottom()
        self._scroll_timer.start()

    def refresh_recording_status(self) -> None:
        logging_on = bool(self.ctrl.cfg.transcript_logging_enabled)
        tx = self.ctrl.transcript
        n_lines = tx.record_count
        noun = "line" if n_lines == 1 else "lines"
        if logging_on:
            self.log_status_dot.set_color(_DOT_COLORS["live"])
            state_word = "Logging"
            self.btn_log_toggle.setText("Stop Logging")
        else:
            self.log_status_dot.set_color(_DOT_COLORS["off"])
            state_word = "Stopped"
            self.btn_log_toggle.setText("Start Logging")

        unsaved_tag = " · unsaved" if tx.has_unsaved else ""
        self.log_status_lbl.setText(f"{state_word} · {n_lines} {noun}{unsaved_tag}")

        bound = tx.bound_filename
        if not bound and tx.session_file is not None and self.ctrl.cfg.transcript_autosave:
            bound = tx.session_file.name
        if bound:
            short = bound if len(bound) <= 28 else f"...{bound[-25:]}"
            self.log_file_lbl.setText(short)
            self.log_file_lbl.setToolTip(str(tx.session_file))
        else:
            self.log_file_lbl.setText("")
            self.log_file_lbl.setToolTip("")

    def _is_log_filtered(self) -> bool:
        return bool(self.log_search_edit.text().strip() or self.log_speaker_filter.currentData())

    def _refresh_log_speaker_filter(self, lines: list[str]) -> None:
        speakers: list[str] = []
        seen: set[str] = set()
        for ln in lines:
            sp = extract_log_speaker(ln)
            if sp and sp not in seen:
                seen.add(sp)
                speakers.append(sp)
        for _sp_id, label in self.ctrl.diarizer.list_speakers():
            clean_lbl = label.strip()
            if clean_lbl and clean_lbl not in seen:
                seen.add(clean_lbl)
                speakers.append(clean_lbl)
        prev = str(self.log_speaker_filter.currentData() or "")
        cur_items = [str(self.log_speaker_filter.itemData(i) or "") for i in range(1, self.log_speaker_filter.count())]
        if cur_items == speakers:
            return
        self.log_speaker_filter.blockSignals(True)
        try:
            self.log_speaker_filter.clear()
            self.log_speaker_filter.addItem("All Speakers", "")
            for sp in speakers:
                self.log_speaker_filter.addItem(sp, sp)
            idx = self.log_speaker_filter.findData(prev)
            self.log_speaker_filter.setCurrentIndex(idx if idx >= 0 else 0)
        finally:
            self.log_speaker_filter.blockSignals(False)

    def sync_transcript_view(self, scroll_to_active: bool = False) -> None:
        self._log_sync_timer.stop()
        self._transcript_dirty = False
        sb = self.transcript_view.verticalScrollBar()
        saved_val = sb.value()

        query = self.log_search_edit.text().strip()
        sp_filter = str(self.log_speaker_filter.currentData() or "").strip()
        is_filtered = bool(query or sp_filter)

        if is_filtered:
            full_entries = self.ctrl.transcript.entries
            self._refresh_log_speaker_filter(full_entries)
            matches = search_transcript_entries(full_entries, query=query, speaker_filter=sp_filter)
            if query:
                if self._pre_filter_follow_log is None:
                    self._pre_filter_follow_log = self._follow_log
                self._follow_log = False
                hits: list[tuple[int, int]] = []
                for m in matches:
                    for local_i in range(len(m.spans)):
                        hits.append((m.entry_index, local_i))
                query_changed = (query.lower() != self._last_search_query) or (sp_filter.lower() != self._last_search_speaker)
                self._last_search_query = query.lower()
                self._last_search_speaker = sp_filter.lower()
                self._search_hits = hits
                if not hits:
                    self._active_match_idx = -1
                elif query_changed or self._active_match_idx < 0:
                    self._active_match_idx = 0
                else:
                    self._active_match_idx = min(self._active_match_idx, len(hits) - 1)

                n_hits = len(hits)
                self.log_match_lbl.setText(f"{self._active_match_idx + 1} / {n_hits}" if n_hits else "0 / 0")
                self.btn_log_prev.setEnabled(n_hits > 0)
                self.btn_log_next.setEnabled(n_hits > 0)
                self.log_search_nav.setVisible(True)

                active_entry_idx, active_local_occ = hits[self._active_match_idx] if n_hits else (-1, -1)
                if self.btn_log_filter_mode.isChecked():
                    display_pairs = [(m.entry_index, m.line) for m in matches]
                else:
                    if sp_filter:
                        sp_low = sp_filter.lower()
                        base_pairs = [
                            (idx, ln)
                            for idx, ln in enumerate(full_entries)
                            if extract_log_speaker(ln).lower() == sp_low
                        ]
                    else:
                        base_pairs = list(enumerate(full_entries))
                    # Bound giant overnight logs (> 1,500 lines) to an 800-line context window
                    if len(base_pairs) > 1500:
                        if active_entry_idx >= 0:
                            pos = next((i for i, (ei, _) in enumerate(base_pairs) if ei == active_entry_idx), 0)
                            hi = min(len(base_pairs), max(800, pos + 400))
                            lo = max(0, hi - 800)
                            display_pairs = base_pairs[lo:hi]
                        else:
                            display_pairs = base_pairs[-800:]
                    else:
                        display_pairs = base_pairs
            else:
                if self._pre_filter_follow_log is not None:
                    self._follow_log = self._pre_filter_follow_log
                    self._pre_filter_follow_log = None
                self._search_hits = []
                self._active_match_idx = -1
                self._last_search_query = ""
                self._last_search_speaker = sp_filter.lower()
                self.log_search_nav.setVisible(False)
                active_entry_idx, active_local_occ = -1, -1
                display_pairs = [(m.entry_index, m.line) for m in matches]
                if len(display_pairs) > 1500:
                    display_pairs = display_pairs[-800:]
        else:
            if self._pre_filter_follow_log is not None:
                self._follow_log = self._pre_filter_follow_log
                self._pre_filter_follow_log = None
            self._search_hits = []
            self._active_match_idx = -1
            self._last_search_query = ""
            self._last_search_speaker = ""
            self.log_search_nav.setVisible(False)
            active_entry_idx, active_local_occ = -1, -1
            tail = self.ctrl.transcript.tail_entries(self._max_log_lines)
            self._refresh_log_speaker_filter(tail)
            display_pairs = list(enumerate(tail))

        self._rendered_display_pairs = display_pairs
        self._rendered_row_by_entry = {ei: row_i for row_i, (ei, _ln) in enumerate(display_pairs)}
        new_lines = [ln for _ei, ln in display_pairs]

        self._programmatic_scroll = True
        try:
            doc_changed = self._apply_log_lines_to_document(new_lines)
            if not display_pairs:
                self.transcript_view.setExtraSelections([])
                if not is_filtered:
                    self._follow_log = True
                self.btn_jump_latest.setVisible(False)
            else:
                self._apply_search_extra_selections(display_pairs, query, active_entry_idx, active_local_occ)
                if query and scroll_to_active and active_entry_idx in self._rendered_row_by_entry:
                    self._scroll_to_log_row(self._rendered_row_by_entry[active_entry_idx])
                elif self._follow_log:
                    if doc_changed:
                        sb.setValue(sb.maximum())
                elif doc_changed:
                    sb.setValue(min(saved_val, sb.maximum()))
                self.btn_jump_latest.setVisible((not query) and (not self._follow_log) and sb.maximum() > 0)
        finally:
            self._programmatic_scroll = False
        if (not query) and self._follow_log and self._rendered_log_count > 0:
            self._scroll_timer.start()
        self.refresh_recording_status()

    # ------------------------------------------------------------------ Full Refresh
    def refresh(self) -> None:
        self._syncing = True
        try:
            self._refresh_inner()
        finally:
            self._syncing = False

    def _refresh_inner(self) -> None:
        cfg = self.ctrl.cfg

        # Look tab
        self.font_combo.setCurrentFont(QFont(cfg.font_family))
        self.bold_btn.setChecked(bool(cfg.bold))
        self.italic_btn.setChecked(bool(cfg.italic))
        self.upper_btn.setChecked(bool(cfg.uppercase))
        self.font_stepper.setValue(int(cfg.font_size))
        self.spacing_stepper.setValue(float(cfg.line_spacing))
        self.align_seg.set_current_data(cfg.align)
        pal = get_palette(cfg.ui_theme)
        self.btn_text_color.set_color(cfg.text_color)
        self.btn_outline_color.set_color(cfg.outline_color)
        self.btn_transcript_text_color.set_color(cfg.transcript_text_color or pal["text"])
        self.btn_translation_text_color.set_color(cfg.translation_text_color or "#FFFFD580")
        expected_render_key = f"{cfg.ui_theme}|{cfg.transcript_text_color}"
        if self._rendered_theme and self._rendered_theme != expected_render_key:
            self._rendered_theme = ""
            if self.isVisible() and self.stack.currentIndex() == 2:
                self.sync_transcript_view()
            else:
                self._transcript_dirty = True
        self.btn_bg_color.set_color(cfg.background_color)
        self.text_opacity_slider.setValue(int(cfg.text_opacity))
        self.text_opacity_lbl.setText(f"{int(cfg.text_opacity)}%")
        self.outline_stepper.setValue(float(cfg.outline_width))
        self.shadow_off_spin.setValue(float(cfg.shadow_offset))
        self.shadow_soft_spin.setValue(float(cfg.shadow_softness))
        self.shadow_disc.set_summary(f"{float(cfg.shadow_offset):.2f} px · {float(cfg.shadow_softness):.2f} px soft")
        self.hl_entities_switch.set_checked_instant(bool(cfg.overlay_highlight_entities))
        self.hl_nouns_switch.set_checked_instant(bool(cfg.overlay_highlight_nouns))
        self.hl_keywords_switch.set_checked_instant(bool(cfg.overlay_highlight_keywords))
        self.btn_hl_entity_color.set_color(cfg.overlay_highlight_entity_color)
        self.btn_hl_keyword_color.set_color(cfg.overlay_highlight_keyword_color)
        idx_bg = self.bg_combo.findData(cfg.background)
        if idx_bg >= 0:
            self.bg_combo.setCurrentIndex(idx_bg)
        self.bg_opacity_slider.setValue(int(cfg.bg_opacity))
        self.bg_opacity_lbl.setText(f"{int(cfg.bg_opacity)}%")
        self.radius_spin.setValue(int(cfg.corner_radius))

        # Captions & Audio tab
        idx_mp = self.model_preset_combo.findText(cfg.model_preset)
        if idx_mp >= 0:
            self.model_preset_combo.setCurrentIndex(idx_mp)
        idx_step = self.step_combo.findData(int(cfg.step_chunks))
        if idx_step >= 0:
            self.step_combo.setCurrentIndex(idx_step)
        rf_norm = 8 if int(cfg.right_frames) < 12 else 16
        idx_la = self.lookahead_combo.findData(rf_norm)
        if idx_la >= 0:
            self.lookahead_combo.setCurrentIndex(idx_la)
        cb_norm = int(cfg.capture_block_ms) if int(cfg.capture_block_ms) in (5, 10, 25) else 10
        idx_cb = self.capture_block_combo.findData(cb_norm)
        if idx_cb >= 0:
            self.capture_block_combo.setCurrentIndex(idx_cb)
        self.agc_switch.set_checked_instant(bool(cfg.use_agc))
        self.refiner_switch.set_checked_instant(bool(cfg.refiner_enabled))
        idx_rm = self.refiner_model_combo.findData(cfg.refiner_model)
        if idx_rm >= 0:
            self.refiner_model_combo.setCurrentIndex(idx_rm)
        idx_rp = self.refiner_prec_combo.findData(cfg.refiner_precision)
        if idx_rp >= 0:
            self.refiner_prec_combo.setCurrentIndex(idx_rp)
        idx_sl = self.src_lang_combo.findData(cfg.source_language)
        if idx_sl >= 0:
            self.src_lang_combo.setCurrentIndex(idx_sl)
        self.dual_sub_switch.set_checked_instant(bool(cfg.dual_subtitles_enabled))
        idx_tl = self.tgt_lang_combo.findData(cfg.target_language)
        if idx_tl >= 0:
            self.tgt_lang_combo.setCurrentIndex(idx_tl)
        idx_tv = self.tr_view_combo.findData(cfg.translation_view)
        if idx_tv >= 0:
            self.tr_view_combo.setCurrentIndex(idx_tv)
        idx_dt = self.dual_trans_combo.findData(cfg.dual_translator)
        if idx_dt >= 0:
            self.dual_trans_combo.setCurrentIndex(idx_dt)
        self.dual_log_switch.set_checked_instant(bool(cfg.dual_log_translations))
        self.dual_flush_gap_spin.setValue(float(cfg.dual_flush_gap_s))
        self.dual_context_spin.setValue(int(cfg.dual_context_lines))
        self.dual_vocab_hints_switch.set_checked_instant(bool(cfg.dual_vocab_hints_enabled))
        dual_on = bool(cfg.dual_subtitles_enabled)
        self.tgt_lang_combo.setEnabled(dual_on)
        self.tr_view_combo.setEnabled(dual_on)
        self.dual_trans_combo.setEnabled(dual_on)
        self.dual_log_switch.setEnabled(dual_on)
        self.dual_flush_gap_spin.setEnabled(dual_on)
        self.dual_context_spin.setEnabled(dual_on)
        self.dual_vocab_hints_switch.setEnabled(dual_on)
        self.btn_reset_dual_adv.setEnabled(dual_on)
        self.adv_dual_disc.set_summary(
            f"{float(cfg.dual_flush_gap_s):.2f}s gap · {int(cfg.dual_context_lines)} ctx · "
            f"{'Vocab locks ON' if cfg.dual_vocab_hints_enabled else 'Vocab locks OFF'}"
        )
        self._sync_dual_trans_subtitle(cfg)
        if self.refiner_sub_lbl is not None:
            m_lbl = {
                "cohere-2b": "Cohere Transcribe 2 (2B, Multi)",
                "cohere-nano": "Cohere Transcribe 2 Nano (Multi)",
                "tdt-v2": "Parakeet TDT v2 (EN)",
                "tdt-v3": "Parakeet TDT v3 (Multi)",
                "canary-1b": "Canary 1B v2 (Multi)",
            }.get(cfg.refiner_model, cfg.refiner_model)
            p_lbl = {
                "fp32": "FP32 (High Accuracy)",
                "fp16": "FP16 (Fast GPU)",
                "q4f16": "Q4F16 (4-bit GPU)",
                "int8": "INT8 (Compact)",
            }.get(cfg.refiner_precision, cfg.refiner_precision.upper())
            self.refiner_sub_lbl.setText(f"{m_lbl} · {p_lbl}")
        self.overlay_polish_switch.set_checked_instant(bool(cfg.overlay_polish_enabled))
        self.refiner_timeout_spin.setValue(float(cfg.refiner_timeout_s))
        self.refiner_retention_spin.setValue(float(cfg.refiner_min_word_retention))
        self.pass3_enabled_switch.set_checked_instant(bool(cfg.pass3_refiner_enabled))
        p3_win = max(30, min(60, int(cfg.pass3_window_s)))
        self.pass3_window_spin.setValue(p3_win)
        self.pass3_retention_spin.setValue(float(cfg.pass3_min_token_retention))
        p3b_on = bool(getattr(cfg, "pass3_speaker_recluster_enabled", False))
        p3b_ens = bool(getattr(cfg, "pass3_speaker_ensemble_enabled", False))
        p3a_on = bool(getattr(cfg, "pass3_acoustic_redecode_enabled", False))
        p3a_beam = max(2, min(4, int(getattr(cfg, "pass3_beam_size", 3) or 3)))
        self.pass3b_recluster_switch.set_checked_instant(p3b_on)
        self.pass3b_ensemble_switch.set_checked_instant(p3b_ens)
        self.pass3a_redecode_switch.set_checked_instant(p3a_on)
        ref_on = bool(cfg.refiner_enabled)
        p3_on = bool(cfg.pass3_refiner_enabled)
        self.overlay_polish_switch.setEnabled(ref_on)
        self.refiner_timeout_spin.setEnabled(ref_on)
        self.refiner_retention_spin.setEnabled(ref_on)
        self.pass3_window_spin.setEnabled(p3_on)
        self.pass3_retention_spin.setEnabled(p3_on)
        self.pass3b_recluster_switch.setEnabled(bool(cfg.speaker_id_enabled))
        self.pass3b_ensemble_switch.setEnabled(bool(cfg.speaker_id_enabled) and p3b_on)
        self.pass3a_redecode_switch.setEnabled(ref_on)
        for b_val, bbtn in self.pass3a_beam_btns:
            bbtn.setEnabled(ref_on and p3a_on)
            bbtn.setChecked(p3a_beam == b_val)
        for preset_s, pbtn in self.pass3_preset_btns:
            pbtn.setEnabled(p3_on)
            pbtn.setChecked(p3_win == preset_s)
        self.btn_reset_ref_adv.setEnabled(ref_on or p3_on or p3b_on or p3b_ens or p3a_on)
        p3_parts = []
        if p3a_on and ref_on:
            p3_parts.append(f"3A b{p3a_beam}")
        if p3b_on and bool(cfg.speaker_id_enabled):
            p3_parts.append("3B+B6" if p3b_ens else "3B")
        if p3_on:
            p3_parts.append(f"3C {p3_win}s")
        p3_tag = ("Pass " + " & ".join(p3_parts)) if p3_parts else "Pass 3 OFF"
        self.adv_refiner_disc.set_summary(
            f"{float(cfg.refiner_timeout_s):.1f}s timeout · {float(cfg.refiner_min_word_retention):.2f} retention · {p3_tag}"
        )

        idx_fl = self.flow_combo.findData(cfg.flow_mode)
        if idx_fl >= 0:
            self.flow_combo.setCurrentIndex(idx_fl)
        self.anim_rollup_switch.set_checked_instant(bool(cfg.animate_rollup))
        self.fade_spin.setValue(int(cfg.fade_ms))
        self.lines_spin.setValue(int(cfg.max_lines))
        self.chars_spin.setValue(int(cfg.max_chars))
        self.width_spin.setValue(int(cfg.width))
        self.clear_spin.setValue(float(cfg.clear_after_s))
        self.sentence_switch.set_checked_instant(bool(cfg.sentence_breaks))
        self.fillers_switch.set_checked_instant(bool(cfg.hide_fillers))
        self.smart_fmt_switch.set_checked_instant(bool(cfg.smart_formatting))
        self.stutter_switch.set_checked_instant(bool(cfg.collapse_stutters))

        self.sp_enable_switch.set_checked_instant(bool(cfg.speaker_id_enabled))
        idx_spm = self.sp_model_combo.findData(cfg.speaker_model)
        if idx_spm >= 0:
            self.sp_model_combo.setCurrentIndex(idx_spm)
        self.sp_vad_btn.setChecked(bool(cfg.speaker_use_vad))
        self.sp_overlay_btn.setChecked(bool(cfg.speaker_show_on_overlay))
        self.sp_colors_btn.setChecked(bool(cfg.speaker_colors_enabled))
        t_val = int(round(max(0.35, min(0.80, float(cfg.speaker_threshold))) * 100))
        self.sp_thresh_slider.setValue(t_val)
        self.sp_thresh_lbl.setText(f"{t_val / 100:.2f}")
        self.sp_max_spin.setValue(int(cfg.speaker_max_count))
        self.sp_asnorm_switch.set_checked_instant(bool(cfg.speaker_asnorm_enabled))
        self.sp_ambig_spin.setValue(float(cfg.speaker_ambiguity_margin))
        self.sp_enroll_qual_spin.setValue(float(cfg.speaker_enroll_min_quality))
        self.sp_collar_spin.setValue(int(cfg.speaker_collar_ms))
        self.sp_min_turn_spin.setValue(float(cfg.speaker_min_turn_s))
        self.sp_strict_cuda_switch.set_checked_instant(bool(cfg.speaker_strict_cuda))
        sp_on = bool(cfg.speaker_id_enabled)
        for sp_w in (
            self.sp_model_combo,
            self.sp_vad_btn,
            self.sp_overlay_btn,
            self.sp_colors_btn,
            self.sp_thresh_slider,
            self.sp_max_spin,
            self.sp_asnorm_switch,
            self.sp_ambig_spin,
            self.sp_enroll_qual_spin,
            self.sp_collar_spin,
            self.sp_min_turn_spin,
            self.sp_strict_cuda_switch,
            self.btn_reset_sp_adv,
        ):
            sp_w.setEnabled(sp_on)
        sp_tag = SpeakerDiarizer.short_model_tag(cfg.speaker_model)
        sp_state_txt = f"{sp_tag} · Match {t_val / 100:.2f} · Max {int(cfg.speaker_max_count)}" if sp_on else "Disabled"
        self.sp_detect_disc.set_summary(sp_state_txt)
        self.adv_speaker_disc.set_summary(
            f"{'AS-Norm ON' if cfg.speaker_asnorm_enabled else 'AS-Norm OFF'} · "
            f"{int(cfg.speaker_collar_ms)}ms collar · {float(cfg.speaker_min_turn_s):.2f}s turn"
        )
        if self.vocab_edit.toPlainText() != cfg.custom_vocab:
            self.vocab_edit.setPlainText(cfg.custom_vocab)
        self._sync_vocab_pack_pills()
        self.kw_watch_switch.set_checked_instant(bool(cfg.keyword_watch_enabled))
        self.kw_notify_switch.set_checked_instant(bool(cfg.keyword_watch_notify_tray))
        self.kw_notify_switch.setEnabled(bool(cfg.keyword_watch_enabled))
        self.kw_cooldown_spin.setValue(int(cfg.keyword_watch_cooldown_s))
        self.kw_cooldown_spin.setEnabled(bool(cfg.keyword_watch_enabled))
        if self.kw_terms_edit.toPlainText() != cfg.keyword_watch_terms:
            self.kw_terms_edit.setPlainText(cfg.keyword_watch_terms)
        self.kw_terms_edit.setEnabled(bool(cfg.keyword_watch_enabled or cfg.overlay_highlight_keywords))

        self.visible_switch.set_checked_instant(bool(cfg.visible))
        self.autostart_switch.set_checked_instant(bool(cfg.autostart_live))
        idx_um = self.ui_mode_combo.findData(cfg.ui_mode)
        if idx_um >= 0:
            self.ui_mode_combo.setCurrentIndex(idx_um)
        self.auto_stop_switch.set_checked_instant(bool(cfg.auto_stop_idle_enabled))
        self.auto_stop_min_spin.setValue(int(cfg.auto_stop_idle_min))
        self.auto_stop_min_spin.setEnabled(bool(cfg.auto_stop_idle_enabled))
        self.auto_stop_unload_switch.set_checked_instant(bool(cfg.auto_stop_unload_gpu))
        self.auto_stop_unload_switch.setEnabled(bool(cfg.auto_stop_idle_enabled))
        self.standby_remind_switch.set_checked_instant(bool(cfg.standby_audio_remind_enabled))
        self.standby_remind_s_spin.setValue(int(cfg.standby_audio_remind_s))
        self.standby_remind_s_spin.setEnabled(bool(cfg.standby_audio_remind_enabled))
        self.standby_cooldown_spin.setValue(int(cfg.standby_audio_cooldown_min))
        self.standby_cooldown_spin.setEnabled(bool(cfg.standby_audio_remind_enabled))
        self.replay_buf_switch.set_checked_instant(bool(cfg.replay_buffer_enabled))
        self.replay_buf_s_spin.setValue(int(cfg.replay_buffer_seconds))
        self.replay_buf_s_spin.setEnabled(bool(cfg.replay_buffer_enabled))
        self.recap_window_spin.setValue(int(cfg.recap_window_min))
        self.telemetry_switch.set_checked_instant(bool(cfg.telemetry_enabled))
        self.debug_attribution_switch.set_checked_instant(bool(cfg.debug_attribution_trace))
        self.debug_soak_switch.set_checked_instant(bool(cfg.debug_soak_metrics))
        idx_prov = self.provider_combo.findData(cfg.provider)
        if idx_prov >= 0:
            self.provider_combo.setCurrentIndex(idx_prov)
        idx_dev = self.device_combo.findData(cfg.device)
        if idx_dev >= 0:
            self.device_combo.setCurrentIndex(idx_dev)
        dev_short = (cfg.device[:18] + "...") if len(cfg.device) > 20 else (cfg.device or "Windows Default")
        prov_short = "NVIDIA CUDA" if cfg.provider == "cuda" else "CPU"
        auto_short = " · Auto-start" if cfg.autostart_live else ""
        self.audio_sys_disc.set_summary(f"{dev_short} · {prov_short}{auto_short}")

        # Transcript tab
        self.autosave_switch.set_checked_instant(bool(cfg.transcript_autosave))
        self.auto_analyze_switch.set_checked_instant(bool(cfg.summary_auto_open_on_stop))
        self.dir_edit.setText(cfg.transcript_dir)
        self.copy_lines_spin.setValue(int(cfg.copy_lines_count))
        self.refresh_recording_status()
        self.refresh_speakers()

        # Header buttons & status
        running = self.ctrl.worker.running
        self.btn_toggle.setText(
            "Pause Captions (Ctrl+Alt+S)" if running else "Start Captions (Ctrl+Alt+S)"
        )
        self.btn_toggle.setIcon(
            make_vector_icon("pause_circle" if running else "play_circle", "#FFFFFF", size=16)
        )
        self.btn_toggle.setIconSize(QSize(16, 16))
        can_unload = (not running) and self.ctrl.has_loaded_gpu_models()
        self.btn_unload_gpu.setVisible(can_unload)
        self.btn_lock.setText("Unlock" if cfg.locked else "Lock")
        self.btn_lock.set_icon_kind("lock" if cfg.locked else "lock_open")
        self.btn_theme.setText(cfg.ui_theme)
        self.set_status(self.ctrl.last_state, self.ctrl.last_status)

    # ------------------------------------------------------------------ Slots
    def _pick_color(self, field_name: str) -> None:
        raw_cur = getattr(self.ctrl.cfg, field_name)
        if not raw_cur:
            pal = get_palette(self.ctrl.cfg.ui_theme)
            raw_cur = "#FFFFD580" if field_name == "translation_text_color" else pal["text"]
        cur = QColor(raw_cur)
        picked = QColorDialog.getColor(cur, self, f"Select {field_name}")
        if picked.isValid():
            setattr(self.ctrl.cfg, field_name, picked.name(QColor.NameFormat.HexArgb).upper())
            self.ctrl.apply_overlay_settings()
            self.refresh()

    def _reset_color(self, field_name: str) -> None:
        setattr(self.ctrl.cfg, field_name, "")
        self.ctrl.apply_overlay_settings()
        self.refresh()

    def _browse_transcript_dir(self) -> None:
        start_dir = str(self.ctrl.transcript.target_dir(self.ctrl.cfg))
        chosen = QFileDialog.getExistingDirectory(self, "Choose Transcripts Folder", start_dir)
        if chosen:
            self.dir_edit.setText(chosen)
            self._on_transcript_cfg_changed()

    def _on_apply_preset(self) -> None:
        name = self.preset_combo.currentText()
        if apply_look_preset(self.ctrl.cfg, name):
            self.ctrl.apply_overlay_settings()
            self.refresh()

    def _on_apply_model_preset(self) -> None:
        name = self.model_preset_combo.currentText()
        if apply_model_preset(self.ctrl.cfg, name):
            self.ctrl.switch_models(reason=f"preset '{name}'")
            self.refresh()

    def _on_look_changed(self) -> None:
        if self._syncing:
            return
        cfg = self.ctrl.cfg
        cfg.font_family = self.font_combo.currentFont().family()
        cfg.bold = self.bold_btn.isChecked()
        cfg.italic = self.italic_btn.isChecked()
        cfg.uppercase = self.upper_btn.isChecked()
        cfg.font_size = self.font_stepper.intValue()
        cfg.line_spacing = float(self.spacing_stepper.value())
        cfg.align = str(self.align_seg.current_data() or "center")
        cfg.text_opacity = self.text_opacity_slider.value()
        self.text_opacity_lbl.setText(f"{cfg.text_opacity}%")
        cfg.outline_width = float(self.outline_stepper.value())
        cfg.shadow_offset = self.shadow_off_spin.value()
        cfg.shadow_softness = self.shadow_soft_spin.value()
        self.shadow_disc.set_summary(f"{cfg.shadow_offset:.2f} px · {cfg.shadow_softness:.2f} px soft")
        cfg.overlay_highlight_entities = self.hl_entities_switch.isChecked()
        cfg.overlay_highlight_nouns = self.hl_nouns_switch.isChecked()
        cfg.overlay_highlight_keywords = self.hl_keywords_switch.isChecked()
        self.kw_terms_edit.setEnabled(bool(cfg.keyword_watch_enabled or cfg.overlay_highlight_keywords))
        cfg.background = str(self.bg_combo.currentData() or "none")
        cfg.bg_opacity = self.bg_opacity_slider.value()
        self.bg_opacity_lbl.setText(f"{cfg.bg_opacity}%")
        cfg.corner_radius = self.radius_spin.value()
        self.ctrl.apply_overlay_settings()

    def _set_all_overlay_highlights(self, enabled: bool) -> None:
        cfg = self.ctrl.cfg
        cfg.overlay_highlight_entities = bool(enabled)
        cfg.overlay_highlight_nouns = bool(enabled)
        cfg.overlay_highlight_keywords = bool(enabled)
        self.ctrl.apply_overlay_settings()
        self.refresh()

    def _on_engine_tuning_changed(self) -> None:
        if self._syncing:
            return
        cfg = self.ctrl.cfg
        cfg.step_chunks = int(self.step_combo.currentData() or 1)
        la_data = self.lookahead_combo.currentData()
        cfg.right_frames = 8 if la_data is None else int(la_data)
        cfg.use_agc = self.agc_switch.isChecked()
        save_config(cfg)
        self.ctrl.worker.apply_live_engine_params()
        if not self.ctrl.worker.running:
            self.set_status(self.ctrl.last_state, self.ctrl.last_status)

    def _on_capture_block_changed(self) -> None:
        if self._syncing:
            return
        cfg = self.ctrl.cfg
        cb_data = self.capture_block_combo.currentData()
        cfg.capture_block_ms = 10 if cb_data is None else int(cb_data)
        save_config(cfg)
        self.ctrl.worker.restart()

    def _on_refiner_prec_changed(self) -> None:
        if self._syncing:
            return
        cfg = self.ctrl.cfg
        cfg.refiner_model = str(self.refiner_model_combo.currentData() or "tdt-v3")
        cfg.refiner_precision = str(self.refiner_prec_combo.currentData() or "fp32")
        save_config(cfg)
        self.ctrl.pass3a_redecoder.bump_epoch()
        self.ctrl.refiner.configure(
            provider=cfg.provider,
            model_kind=cfg.refiner_model,
            precision=cfg.refiner_precision,
        )
        gc.collect()
        self.refresh()

    def _sync_dual_trans_subtitle(self, cfg: OverlayConfig) -> None:
        lbl = getattr(self, "dual_trans_sub_lbl", None)
        if lbl is None:
            return
        if cfg.dual_translator == "canary_ast":
            if not cfg.refiner_enabled or cfg.refiner_model != "canary-1b":
                lbl.setText("Requires 2nd-Pass GPU Polish enabled with Canary 1B v2 (Multi)")
            else:
                lbl.setText("0 extra VRAM GPU speech translation (EN <-> 25 European languages)")
        elif cfg.dual_translator == "local_llm":
            lbl.setText("Uses Analyzer LLM endpoint for all 16 languages (incl. Hebrew & Yiddish)")
        else:
            lbl.setText("Auto uses Canary-1B AST when loaded, otherwise Analyzer LLM")

    def _on_captions_changed(self) -> None:
        if self._syncing:
            return
        cfg = self.ctrl.cfg
        cfg.refiner_enabled = self.refiner_switch.isChecked()
        cfg.overlay_polish_enabled = self.overlay_polish_switch.isChecked()
        cfg.refiner_timeout_s = round(float(self.refiner_timeout_spin.value()), 1)
        cfg.refiner_min_word_retention = round(float(self.refiner_retention_spin.value()), 2)
        cfg.pass3_refiner_enabled = self.pass3_enabled_switch.isChecked()
        cfg.pass3_window_s = max(30, min(60, int(self.pass3_window_spin.value())))
        cfg.pass3_min_token_retention = round(float(self.pass3_retention_spin.value()), 2)
        cfg.pass3_speaker_recluster_enabled = self.pass3b_recluster_switch.isChecked()
        cfg.pass3_speaker_ensemble_enabled = self.pass3b_ensemble_switch.isChecked()
        cfg.pass3_acoustic_redecode_enabled = self.pass3a_redecode_switch.isChecked()
        p3a_beam = max(2, min(4, int(getattr(cfg, "pass3_beam_size", 3) or 3)))
        cfg.pass3_beam_size = p3a_beam
        self.overlay_polish_switch.setEnabled(cfg.refiner_enabled)
        self.refiner_timeout_spin.setEnabled(cfg.refiner_enabled)
        self.refiner_retention_spin.setEnabled(cfg.refiner_enabled)
        self.pass3_window_spin.setEnabled(cfg.pass3_refiner_enabled)
        self.pass3_retention_spin.setEnabled(cfg.pass3_refiner_enabled)
        self.pass3b_recluster_switch.setEnabled(bool(cfg.speaker_id_enabled))
        self.pass3b_ensemble_switch.setEnabled(bool(cfg.speaker_id_enabled) and cfg.pass3_speaker_recluster_enabled)
        self.pass3a_redecode_switch.setEnabled(cfg.refiner_enabled)
        for b_val, bbtn in self.pass3a_beam_btns:
            bbtn.setEnabled(cfg.refiner_enabled and cfg.pass3_acoustic_redecode_enabled)
            bbtn.setChecked(p3a_beam == b_val)
        for preset_s, pbtn in self.pass3_preset_btns:
            pbtn.setEnabled(cfg.pass3_refiner_enabled)
            pbtn.setChecked(cfg.pass3_window_s == preset_s)
        self.btn_reset_ref_adv.setEnabled(
            cfg.refiner_enabled
            or cfg.pass3_refiner_enabled
            or cfg.pass3_speaker_recluster_enabled
            or cfg.pass3_speaker_ensemble_enabled
            or cfg.pass3_acoustic_redecode_enabled
        )
        p3_parts = []
        if cfg.pass3_acoustic_redecode_enabled and cfg.refiner_enabled:
            p3_parts.append(f"3A b{p3a_beam}")
        if cfg.pass3_speaker_recluster_enabled and bool(cfg.speaker_id_enabled):
            p3_parts.append("3B+B6" if cfg.pass3_speaker_ensemble_enabled else "3B")
        if cfg.pass3_refiner_enabled:
            p3_parts.append(f"3C {cfg.pass3_window_s}s")
        p3_tag = ("Pass " + " & ".join(p3_parts)) if p3_parts else "Pass 3 OFF"
        self.adv_refiner_disc.set_summary(
            f"{cfg.refiner_timeout_s:.1f}s timeout · {cfg.refiner_min_word_retention:.2f} retention · {p3_tag}"
        )
        cfg.source_language = str(self.src_lang_combo.currentData() or "en")
        cfg.dual_subtitles_enabled = self.dual_sub_switch.isChecked()
        cfg.target_language = str(self.tgt_lang_combo.currentData() or "en")
        cfg.translation_view = str(self.tr_view_combo.currentData() or "per_turn")
        cfg.dual_translator = str(self.dual_trans_combo.currentData() or "auto")
        cfg.dual_log_translations = self.dual_log_switch.isChecked()
        cfg.dual_flush_gap_s = round(float(self.dual_flush_gap_spin.value()), 2)
        cfg.dual_context_lines = int(self.dual_context_spin.value())
        cfg.dual_vocab_hints_enabled = self.dual_vocab_hints_switch.isChecked()
        self.tgt_lang_combo.setEnabled(cfg.dual_subtitles_enabled)
        self.tr_view_combo.setEnabled(cfg.dual_subtitles_enabled)
        self.dual_trans_combo.setEnabled(cfg.dual_subtitles_enabled)
        self.dual_log_switch.setEnabled(cfg.dual_subtitles_enabled)
        self.dual_flush_gap_spin.setEnabled(cfg.dual_subtitles_enabled)
        self.dual_context_spin.setEnabled(cfg.dual_subtitles_enabled)
        self.dual_vocab_hints_switch.setEnabled(cfg.dual_subtitles_enabled)
        self.btn_reset_dual_adv.setEnabled(cfg.dual_subtitles_enabled)
        self.adv_dual_disc.set_summary(
            f"{cfg.dual_flush_gap_s:.2f}s gap · {cfg.dual_context_lines} ctx · "
            f"{'Vocab locks ON' if cfg.dual_vocab_hints_enabled else 'Vocab locks OFF'}"
        )
        self._sync_dual_trans_subtitle(cfg)
        if not cfg.refiner_enabled:
            self.ctrl.pass3a_redecoder.stop()
            self.ctrl.refiner.unload()
            gc.collect()
        cfg.flow_mode = str(self.flow_combo.currentData() or "rollup")
        cfg.animate_rollup = self.anim_rollup_switch.isChecked()
        cfg.fade_ms = self.fade_spin.value()
        cfg.max_lines = self.lines_spin.value()
        cfg.max_chars = self.chars_spin.value()
        cfg.width = self.width_spin.value()
        cfg.clear_after_s = self.clear_spin.value()
        cfg.sentence_breaks = self.sentence_switch.isChecked()
        cfg.hide_fillers = self.fillers_switch.isChecked()
        cfg.smart_formatting = self.smart_fmt_switch.isChecked()
        cfg.collapse_stutters = self.stutter_switch.isChecked()
        cfg.visible = self.visible_switch.isChecked()
        cfg.autostart_live = self.autostart_switch.isChecked()
        cfg.auto_stop_idle_enabled = self.auto_stop_switch.isChecked()
        cfg.auto_stop_idle_min = self.auto_stop_min_spin.value()
        cfg.auto_stop_unload_gpu = self.auto_stop_unload_switch.isChecked()
        cfg.standby_audio_remind_enabled = self.standby_remind_switch.isChecked()
        cfg.standby_audio_remind_s = self.standby_remind_s_spin.value()
        cfg.standby_audio_cooldown_min = self.standby_cooldown_spin.value()
        cfg.replay_buffer_enabled = self.replay_buf_switch.isChecked()
        cfg.replay_buffer_seconds = self.replay_buf_s_spin.value()
        cfg.recap_window_min = self.recap_window_spin.value()
        cfg.keyword_watch_enabled = self.kw_watch_switch.isChecked()
        cfg.keyword_watch_notify_tray = self.kw_notify_switch.isChecked()
        cfg.keyword_watch_cooldown_s = self.kw_cooldown_spin.value()
        self.kw_notify_switch.setEnabled(cfg.keyword_watch_enabled)
        self.kw_cooldown_spin.setEnabled(cfg.keyword_watch_enabled)
        self.kw_terms_edit.setEnabled(cfg.keyword_watch_enabled)
        self.auto_stop_min_spin.setEnabled(cfg.auto_stop_idle_enabled)
        self.auto_stop_unload_switch.setEnabled(cfg.auto_stop_idle_enabled)
        self.standby_remind_s_spin.setEnabled(cfg.standby_audio_remind_enabled)
        self.standby_cooldown_spin.setEnabled(cfg.standby_audio_remind_enabled)
        self.replay_buf_s_spin.setEnabled(cfg.replay_buffer_enabled)
        cfg.telemetry_enabled = self.telemetry_switch.isChecked()
        cfg.debug_attribution_trace = self.debug_attribution_switch.isChecked()
        cfg.debug_soak_metrics = self.debug_soak_switch.isChecked()
        cfg.ui_mode = str(self.ui_mode_combo.currentData() or "native_gui")
        dev_short = (cfg.device[:18] + "...") if len(cfg.device) > 20 else (cfg.device or "Windows Default")
        prov_short = "NVIDIA CUDA" if cfg.provider == "cuda" else "CPU"
        auto_short = " · Auto-start" if cfg.autostart_live else ""
        self.audio_sys_disc.set_summary(f"{dev_short} · {prov_short}{auto_short}")
        self.ctrl.apply_overlay_settings()

    def _rebuild_vocab_pack_pills(self) -> None:
        while self._vocab_pack_grid.count():
            item = self._vocab_pack_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._vocab_pack_buttons.clear()
        self._vocab_pack_infos = list_vocab_packs()
        if not self._vocab_pack_infos:
            empty_lbl = QLabel("No .vocab packs found in vocab_packs/")
            empty_lbl.setObjectName("iosRowSub")
            self._vocab_pack_grid.addWidget(empty_lbl, 0, 0, 1, 2)
            self._vocab_pack_grid.setColumnStretch(0, 1)
            self._vocab_pack_grid.setColumnStretch(1, 1)
            return
        for idx, pk in enumerate(self._vocab_pack_infos):
            btn = IOSPillToggle(pk.title.replace("&", "&&"), tint=True)
            tip = f"{pk.title} ({pk.rule_count} rules)"
            if pk.description:
                tip = f"{tip}\n{pk.description}"
            btn.setToolTip(tip)
            btn.toggled.connect(self._on_vocab_packs_toggled)
            self._vocab_pack_buttons[pk.pack_id] = btn
            self._vocab_pack_grid.addWidget(btn, idx // 2, idx % 2)
        self._vocab_pack_grid.setColumnStretch(0, 1)
        self._vocab_pack_grid.setColumnStretch(1, 1)

    def _sync_vocab_pack_pills(self) -> None:
        enabled = set(getattr(self.ctrl.cfg, "enabled_vocab_packs", ()) or ())
        active_rules = 0
        active_packs = 0
        info_map = {pk.pack_id: pk for pk in self._vocab_pack_infos}
        for pid, btn in self._vocab_pack_buttons.items():
            on = pid in enabled
            btn.blockSignals(True)
            try:
                btn.setChecked(on)
            finally:
                btn.blockSignals(False)
            if on:
                active_packs += 1
                pk = info_map.get(pid)
                if pk is not None:
                    active_rules += pk.rule_count
        if active_packs:
            noun = "pack" if active_packs == 1 else "packs"
            self.vocab_packs_sub.setText(f"{active_packs} {noun} · {active_rules} rules")
        else:
            self.vocab_packs_sub.setText("0 active")

    def _on_vocab_packs_toggled(self, _checked: bool = False) -> None:
        if self._syncing:
            return
        selected = [
            pk.pack_id
            for pk in self._vocab_pack_infos
            if (btn := self._vocab_pack_buttons.get(pk.pack_id)) is not None and btn.isChecked()
        ]
        self.ctrl.cfg.enabled_vocab_packs = selected
        self._sync_vocab_pack_pills()
        self.ctrl.apply_overlay_settings()

    def _on_import_vocab_pack(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Import Vocab Pack",
            str(VOCAB_PACKS_DIR),
            "Vocab Packs (*.vocab *.txt);;All Files (*.*)",
        )
        if not chosen:
            return
        src = Path(chosen)
        try:
            raw_bytes = src.read_bytes()
            needs_norm = raw_bytes.startswith(b"\xef\xbb\xbf") or (b"\r" in raw_bytes)
            raw = raw_bytes.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        except Exception as exc:
            self.vocab_packs_sub.setText(f"Import failed: {exc}")
            return
        entries = parse_vocab_entries(raw)
        if not entries:
            self.vocab_packs_sub.setText("No valid 'heard => Replacement' rules found")
            return
        slug = sanitize_vocab_pack_id(src.name)
        VOCAB_PACKS_DIR.mkdir(parents=True, exist_ok=True)
        dst = VOCAB_PACKS_DIR / f"{slug}.vocab"
        try:
            if src.resolve() != dst.resolve() or needs_norm:
                tmp = dst.with_suffix(".vocab.tmp")
                with tmp.open("w", encoding="utf-8", newline="\n") as f:
                    f.write(raw.rstrip("\n") + "\n")
                tmp.replace(dst)
        except Exception as exc:
            self.vocab_packs_sub.setText(f"Could not save pack: {exc}")
            return
        if slug not in self.ctrl.cfg.enabled_vocab_packs:
            self.ctrl.cfg.enabled_vocab_packs = [*self.ctrl.cfg.enabled_vocab_packs, slug]
        self._rebuild_vocab_pack_pills()
        self._sync_vocab_pack_pills()
        self.ctrl.buffer.invalidate_vocab_cache()
        self.ctrl.transcript.invalidate_vocab_cache()
        self.ctrl.apply_overlay_settings()
        warnings = validate_vocab_pack_text(raw)
        warn_note = f" ({len(warnings)} hygiene warning(s))" if warnings else ""
        self.vocab_packs_sub.setText(f"Imported {slug} ({len(entries)} rules){warn_note}")

    def _on_export_vocab_pack(self) -> None:
        export_dir = self.ctrl.transcript.target_dir(self.ctrl.cfg)
        export_dir.mkdir(parents=True, exist_ok=True)
        default_dst = str(export_dir / "custom_export.vocab")
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Export Vocab Pack",
            default_dst,
            "Vocab Pack (*.vocab);;All Files (*.*)",
        )
        if not chosen:
            return
        target = Path(chosen)
        if target.suffix.lower() != ".vocab":
            target = target.with_suffix(".vocab")
        eff = resolve_effective_vocab_text(self.ctrl.cfg)
        entries = parse_vocab_entries(eff)
        if not entries:
            self.vocab_packs_sub.setText("Nothing to export (no active rules)")
            return
        # Deduplicate keeping last-wins order (matches runtime precedence)
        dedup: dict[str, tuple[str, str]] = {}
        for src_k, dst_v in entries:
            dedup[src_k.lower()] = (src_k, dst_v)
        lines = [
            f"# Title: {target.stem.replace('_', ' ').replace('-', ' ').title()}",
            "# Description: Exported from Rhythm-ASR",
            "",
            *(f"{s} => {d}" for s, d in dedup.values()),
        ]
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".vocab.tmp")
            with tmp.open("w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(lines) + "\n")
            tmp.replace(target)
            self.vocab_packs_sub.setText(f"Exported {len(dedup)} rules to {target.name}")
        except Exception as exc:
            self.vocab_packs_sub.setText(f"Export failed: {exc}")

    def _on_vocab_changed(self) -> None:
        if self._syncing:
            return
        self.ctrl.cfg.custom_vocab = self.vocab_edit.toPlainText()
        self.ctrl.apply_overlay_settings()

    def _on_keyword_terms_changed(self) -> None:
        if self._syncing:
            return
        self.ctrl.cfg.keyword_watch_terms = self.kw_terms_edit.toPlainText()
        self.ctrl.apply_overlay_settings()

    def _on_speaker_changed(self) -> None:
        if self._syncing:
            return
        cfg = self.ctrl.cfg
        cfg.speaker_id_enabled = self.sp_enable_switch.isChecked()
        if not cfg.speaker_id_enabled:
            self.ctrl.pass3b_reclusterer.stop()
            self.ctrl.diarizer.unload()
            gc.collect()
        cfg.speaker_use_vad = self.sp_vad_btn.isChecked()
        cfg.speaker_show_on_overlay = self.sp_overlay_btn.isChecked()
        cfg.speaker_colors_enabled = self.sp_colors_btn.isChecked()
        cfg.speaker_threshold = self.sp_thresh_slider.value() / 100.0
        self.sp_thresh_lbl.setText(f"{cfg.speaker_threshold:.2f}")
        cfg.speaker_max_count = self.sp_max_spin.value()
        cfg.speaker_asnorm_enabled = self.sp_asnorm_switch.isChecked()
        cfg.speaker_ambiguity_margin = round(float(self.sp_ambig_spin.value()), 3)
        cfg.speaker_enroll_min_quality = round(float(self.sp_enroll_qual_spin.value()), 2)
        cfg.speaker_collar_ms = int(self.sp_collar_spin.value())
        cfg.speaker_min_turn_s = round(float(self.sp_min_turn_spin.value()), 2)
        cfg.speaker_strict_cuda = self.sp_strict_cuda_switch.isChecked()
        for sp_w in (
            self.sp_model_combo,
            self.sp_vad_btn,
            self.sp_overlay_btn,
            self.sp_colors_btn,
            self.sp_thresh_slider,
            self.sp_max_spin,
            self.sp_asnorm_switch,
            self.sp_ambig_spin,
            self.sp_enroll_qual_spin,
            self.sp_collar_spin,
            self.sp_min_turn_spin,
            self.sp_strict_cuda_switch,
            self.btn_reset_sp_adv,
        ):
            sp_w.setEnabled(cfg.speaker_id_enabled)
        self.pass3b_recluster_switch.setEnabled(cfg.speaker_id_enabled)
        self.pass3b_ensemble_switch.setEnabled(
            cfg.speaker_id_enabled and bool(cfg.pass3_speaker_recluster_enabled)
        )
        sp_tag = SpeakerDiarizer.short_model_tag(cfg.speaker_model)
        sp_state_txt = f"{sp_tag} · Match {cfg.speaker_threshold:.2f} · Max {int(cfg.speaker_max_count)}" if cfg.speaker_id_enabled else "Disabled"
        self.sp_detect_disc.set_summary(sp_state_txt)
        self.adv_speaker_disc.set_summary(
            f"{'AS-Norm ON' if cfg.speaker_asnorm_enabled else 'AS-Norm OFF'} · "
            f"{cfg.speaker_collar_ms}ms collar · {cfg.speaker_min_turn_s:.2f}s turn"
        )
        self.ctrl.diarizer.configure(
            cfg.speaker_threshold,
            cfg.speaker_max_count,
            model_choice=cfg.speaker_model,
            provider=cfg.provider,
            use_vad=cfg.speaker_use_vad,
            collar_ms=cfg.speaker_collar_ms,
            min_turn_s=cfg.speaker_min_turn_s,
            ambiguity_margin=cfg.speaker_ambiguity_margin,
            enroll_min_quality=cfg.speaker_enroll_min_quality,
            asnorm_enabled=cfg.speaker_asnorm_enabled,
            strict_cuda=cfg.speaker_strict_cuda,
        )
        self.ctrl.apply_overlay_settings()

    def _set_pass3_window_preset(self, seconds: int) -> None:
        if self._syncing:
            return
        target = max(30, min(60, int(seconds)))
        if int(self.pass3_window_spin.value()) != target:
            self.pass3_window_spin.setValue(target)
        else:
            for preset_s, pbtn in self.pass3_preset_btns:
                pbtn.setChecked(preset_s == target)

    def _set_pass3_beam_size(self, beam_size: int) -> None:
        if self._syncing:
            return
        target = max(2, min(4, int(beam_size)))
        self.ctrl.cfg.pass3_beam_size = target
        for b_val, bbtn in self.pass3a_beam_btns:
            bbtn.setChecked(b_val == target)
        self._on_captions_changed()

    def _reset_advanced_refiner_defaults(self) -> None:
        cfg = self.ctrl.cfg
        cfg.refiner_timeout_s = 6.0
        cfg.refiner_min_word_retention = 0.40
        cfg.pass3_window_s = 45
        cfg.pass3_min_token_retention = 0.78
        cfg.pass3_speaker_recluster_enabled = False
        cfg.pass3_speaker_ensemble_enabled = False
        cfg.pass3_acoustic_redecode_enabled = False
        cfg.pass3_beam_size = 3
        self.ctrl.apply_overlay_settings()
        self.refresh()

    def _reset_advanced_dual_defaults(self) -> None:
        cfg = self.ctrl.cfg
        cfg.dual_flush_gap_s = 1.15
        cfg.dual_context_lines = 2
        cfg.dual_vocab_hints_enabled = True
        self.ctrl.apply_overlay_settings()
        self.refresh()

    def _reset_advanced_speaker_defaults(self) -> None:
        cfg = self.ctrl.cfg
        cfg.speaker_asnorm_enabled = True
        cfg.speaker_ambiguity_margin = 0.035
        cfg.speaker_enroll_min_quality = 0.52
        cfg.speaker_collar_ms = 120
        cfg.speaker_min_turn_s = 0.45
        cfg.speaker_strict_cuda = True
        self.ctrl.diarizer.configure(
            cfg.speaker_threshold,
            cfg.speaker_max_count,
            model_choice=cfg.speaker_model,
            provider=cfg.provider,
            use_vad=cfg.speaker_use_vad,
            collar_ms=cfg.speaker_collar_ms,
            min_turn_s=cfg.speaker_min_turn_s,
            ambiguity_margin=cfg.speaker_ambiguity_margin,
            enroll_min_quality=cfg.speaker_enroll_min_quality,
            asnorm_enabled=cfg.speaker_asnorm_enabled,
            strict_cuda=cfg.speaker_strict_cuda,
        )
        self.ctrl.apply_overlay_settings()
        self.refresh()

    def _on_audio_changed(self) -> None:
        if self._syncing:
            return
        cfg = self.ctrl.cfg
        cfg.device = str(self.device_combo.currentData() or "")
        cfg.provider = str(self.provider_combo.currentData() or "cuda")
        cfg.speaker_model = str(self.sp_model_combo.currentData() or "redimnet2_plus")
        self.ctrl.switch_models(reason="audio/model settings changed")

    def _on_transcript_cfg_changed(self) -> None:
        if self._syncing:
            return
        cfg = self.ctrl.cfg
        cfg.transcript_autosave = self.autosave_switch.isChecked()
        cfg.summary_auto_open_on_stop = self.auto_analyze_switch.isChecked()
        cfg.transcript_dir = self.dir_edit.text().strip()
        cfg.copy_lines_count = self.copy_lines_spin.value()
        save_config(cfg)

    def _on_rename_speaker(self) -> None:
        sp_id = str(self.speaker_combo.currentData() or "")
        if not sp_id:
            return
        canon_id = self.ctrl.rename_speaker(sp_id, self.rename_edit.text().strip())
        self.rename_edit.clear()
        self.refresh_speakers()
        if canon_id:
            idx = self.speaker_combo.findData(canon_id)
            if idx >= 0:
                self.speaker_combo.setCurrentIndex(idx)

    def _on_merge_speakers(self) -> None:
        src_id = str(self.speaker_combo.currentData() or "")
        tgt_id = str(self.merge_target_combo.currentData() or "")
        if not src_id or not tgt_id or src_id == tgt_id:
            return
        if self.ctrl.merge_speakers(src_id, tgt_id):
            self.refresh_speakers()
            idx = self.speaker_combo.findData(tgt_id)
            if idx >= 0:
                self.speaker_combo.setCurrentIndex(idx)

    def _on_save_voiceprint(self) -> None:
        sp_id = str(self.speaker_combo.currentData() or "")
        if not sp_id:
            return
        typed = self.rename_edit.text().strip()
        if typed:
            sp_id = self.ctrl.rename_speaker(sp_id, typed)
            self.rename_edit.clear()
        self.ctrl.save_speaker_voiceprint(sp_id)
        self.refresh_speakers()

    def _on_delete_voiceprint(self) -> None:
        name = str(self.saved_vp_combo.currentData() or "")
        if not name:
            return
        self.ctrl.delete_speaker_voiceprint(name)
        self.refresh_speakers()
