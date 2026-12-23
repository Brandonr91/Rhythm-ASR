"""Stitch iOS-redesigned 3-tab Settings panel for Parakeet ASR."""

from __future__ import annotations

import gc
import html
import re
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QTextCursor
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDialog,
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

from gui_config import (
    LOOK_PRESETS,
    MODEL_PRESETS,
    apply_look_preset,
    apply_model_preset,
    save_config,
)
from ios_widgets import (
    IOSCard,
    IOSColorChip,
    IOSPillToggle,
    IOSSegmentedControl,
    IOSStepper,
    IOSToggleSwitch,
    StatusDot,
    make_section_header,
)
from speaker_id import SpeakerDiarizer, speaker_color
from ui_theme import UI_THEMES, get_palette

if TYPE_CHECKING:
    from overlay_app import OverlayApp

_LINE_RE = re.compile(r"^(\[\d{2}:\d{2}:\d{2}\])\s+([^:\n]{1,32}:)\s*(.*)$")
_TS_ONLY_RE = re.compile(r"^(\[\d{2}:\d{2}:\d{2}\])\s+(.*)$")

_DOT_COLORS = {
    "live": "#7AE59B",
    "loading": "#F2C14E",
    "error": "#FF6B6B",
    "off": "#8A8F99",
}


class SaveTranscriptDialog(QDialog):
    """Non-blocking, theme-matched filename prompt for saving/binding a session transcript."""

    saved = Signal(object, str)  # (Path(folder), filename)

    def __init__(
        self,
        folder: Path,
        suggested_name: str,
        line_count: int,
        reason: str = "save_as",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._folder = Path(folder)
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setMinimumWidth(430)
        self.resize(450, 210)

        if reason == "stop_logging":
            self.setWindowTitle("Save Transcript - Logging Stopped")
            title_txt = "Logging Stopped - Save Transcript?"
            sub_txt = (
                f"{line_count} unsaved line(s). Enter a filename to save, "
                "or click Not Now to keep them in the Live Log."
            )
            save_label = "Save Transcript"
        elif reason == "pause":
            self.setWindowTitle("Save Transcript - Captions Paused")
            title_txt = "Captions Paused - Save Transcript?"
            sub_txt = (
                f"{line_count} unsaved line(s). Saving binds this filename so "
                "resuming keeps updating it."
            )
            save_label = "Save Transcript"
        else:
            self.setWindowTitle("Save Transcript As")
            title_txt = "Save Session Transcript"
            sub_txt = (
                f"{line_count} line(s) captured. Captions keep running while you save; "
                "new lines and polishes will keep updating this file."
            )
            save_label = "Save && Follow"

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        hdr = QLabel(title_txt)
        hdr.setObjectName("iosStatusTitle")
        lay.addWidget(hdr)

        sub = QLabel(sub_txt)
        sub.setObjectName("iosRowSub")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        fn_lbl = QLabel("File Name")
        fn_lbl.setObjectName("iosRowTitle")
        lay.addWidget(fn_lbl)

        self.name_edit = QLineEdit(suggested_name)
        self.name_edit.setPlaceholderText("e.g. macro-interview.txt")
        self.name_edit.returnPressed.connect(self._on_save)
        lay.addWidget(self.name_edit)

        dir_row = QHBoxLayout()
        dir_row.setContentsMargins(0, 0, 0, 0)
        dir_row.setSpacing(6)
        self.dir_lbl = QLabel()
        self.dir_lbl.setObjectName("iosRowSub")
        self.dir_lbl.setWordWrap(False)
        self.dir_lbl.setMinimumWidth(0)
        self._update_folder_label()
        btn_dir = QPushButton("Folder...")
        btn_dir.setObjectName("compactPillBtn")
        btn_dir.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_dir.clicked.connect(self._pick_folder)
        dir_row.addWidget(self.dir_lbl, 1)
        dir_row.addWidget(btn_dir)
        lay.addLayout(dir_row)

        btns = QHBoxLayout()
        btns.setContentsMargins(0, 6, 0, 0)
        btns.setSpacing(8)
        btns.addStretch(1)
        btn_cancel = QPushButton("Not Now" if reason != "save_as" else "Cancel")
        btn_cancel.setObjectName("compactPillBtn")
        btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton(save_label)
        btn_save.setObjectName("compactPrimaryBtn")
        btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_save.setDefault(True)
        btn_save.clicked.connect(self._on_save)
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_save)
        lay.addLayout(btns)

        # Pre-select filename stem so user can immediately type a custom name + Enter
        stem_end = suggested_name.rfind(".")
        self.name_edit.setFocus()
        if stem_end > 0:
            self.name_edit.setSelection(0, stem_end)
        else:
            self.name_edit.selectAll()

    def _update_folder_label(self) -> None:
        full = str(self._folder)
        elided = self.dir_lbl.fontMetrics().elidedText(full, Qt.TextElideMode.ElideMiddle, 315)
        self.dir_lbl.setText(elided)
        self.dir_lbl.setToolTip(full)

    def _pick_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Choose Transcript Folder", str(self._folder))
        if chosen:
            self._folder = Path(chosen)
            self._update_folder_label()

    def _on_save(self) -> None:
        raw_name = self.name_edit.text().strip()
        self.saved.emit(self._folder, raw_name)
        self.accept()


class SettingsWindow(QWidget):
    """Stitch iOS grouped-card Settings panel: Look, Captions & Audio, Transcript."""

    def __init__(self, app_ctrl: "OverlayApp") -> None:
        super().__init__(None)
        self.ctrl = app_ctrl
        self.setWindowTitle("Parakeet ASR - Settings")
        self.setMinimumWidth(548)
        self.resize(560, 880)
        self._did_initial_fit = False
        self._syncing = False
        self._switches: list[IOSToggleSwitch] = []
        self._rendered_log_count: int = 0
        self._max_log_lines: int = 400
        self._follow_log: bool = True
        self._programmatic_scroll: bool = False
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.setInterval(0)
        self._scroll_timer.timeout.connect(self._scroll_log_to_bottom)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_header())

        self.stack = QStackedWidget()
        self.stack.addWidget(self._wrap_scroll(self._build_look_tab()))
        self.stack.addWidget(self._wrap_scroll(self._build_captions_tab()))
        self.stack.addWidget(self._build_transcript_tab())
        root.addWidget(self.stack, 1)

        root.addWidget(self._build_footer())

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
        self.btn_theme.setToolTip("Switch UI theme (Dark / OLED / Light)")
        self.btn_theme.clicked.connect(self._open_theme_menu)

        self.btn_quit = QPushButton("Quit")
        self.btn_quit.setObjectName("dangerBtn")
        self.btn_quit.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_quit.setToolTip("Quit Parakeet ASR completely")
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

        # 2x2 Quick action pills
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)

        self.btn_locate = QPushButton("Locate Box (5s)")
        self.btn_locate.setObjectName("secondaryPillBtn")
        self.btn_locate.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_locate.clicked.connect(self.ctrl.locate_box)

        self.btn_test = QPushButton("Test Caption")
        self.btn_test.setObjectName("secondaryPillBtn")
        self.btn_test.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_test.clicked.connect(self.ctrl.show_test_caption)

        self.btn_lock = QPushButton("Lock Click-Through")
        self.btn_lock.setObjectName("secondaryPillBtn")
        self.btn_lock.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_lock.clicked.connect(self.ctrl.toggle_lock)

        self.btn_snap = QPushButton("Snap Bottom Center")
        self.btn_snap.setObjectName("secondaryPillBtn")
        self.btn_snap.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_snap.clicked.connect(self.ctrl.overlay.snap_bottom_center)

        grid.addWidget(self.btn_locate, 0, 0)
        grid.addWidget(self.btn_test, 0, 1)
        grid.addWidget(self.btn_lock, 1, 0)
        grid.addWidget(self.btn_snap, 1, 1)
        col.addLayout(grid)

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
        btn_apply_preset.clicked.connect(self._on_apply_preset)
        pr_lay.addLayout(p_left, 1)
        pr_lay.addWidget(btn_apply_preset, 0, Qt.AlignmentFlag.AlignBottom)
        typo_card.add_widget_row(preset_row)

        self.font_combo = QFontComboBox()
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
        self.btn_text_color = IOSColorChip("Text ")
        self.btn_text_color.clicked.connect(lambda: self._pick_color("text_color"))
        self.btn_outline_color = IOSColorChip("")
        self.btn_outline_color.clicked.connect(lambda: self._pick_color("outline_color"))
        cr.addWidget(self.btn_text_color)
        cr.addWidget(self.btn_outline_color)
        col_card.add_row("Colors", color_wrap)

        self.text_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.text_opacity_slider.setRange(30, 100)
        self.text_opacity_slider.valueChanged.connect(self._on_look_changed)
        self.text_opacity_lbl = QLabel("100%")
        col_card.add_slider_row("Text Opacity", self.text_opacity_lbl, self.text_opacity_slider)

        self.outline_stepper = IOSStepper(0.0, 6.0, 0.5, 2, suffix=" px", value=2.0, min_label_width=58)
        self.outline_stepper.valueChanged.connect(self._on_look_changed)
        col_card.add_row("Outline Width", self.outline_stepper)

        shadow_wrap = QWidget()
        sh = QHBoxLayout(shadow_wrap)
        sh.setContentsMargins(0, 0, 0, 0)
        sh.setSpacing(6)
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
        sh.addWidget(self.shadow_off_spin)
        sh.addWidget(self.shadow_soft_spin)
        col_card.add_row("Shadow", shadow_wrap)
        col.addWidget(col_card)

        # BACKGROUND
        col.addWidget(make_section_header("Background"))
        bg_card = IOSCard()

        self.bg_combo = QComboBox()
        self.bg_combo.addItem("None (OLED Pitch Black)", "none")
        self.bg_combo.addItem("Per-Line Pill", "line")
        self.bg_combo.addItem("Full Block", "block")
        self._compact_combo(self.bg_combo, 195)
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
        self._compact_combo(self.model_preset_combo, 280)
        mp_left.addWidget(mp_lbl)
        mp_left.addWidget(self.model_preset_combo)
        btn_apply_mp = QPushButton("Apply Preset")
        btn_apply_mp.setObjectName("tintActionBtn")
        btn_apply_mp.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_apply_mp.clicked.connect(self._on_apply_model_preset)
        mp_lay.addLayout(mp_left, 1)
        mp_lay.addWidget(btn_apply_mp, 0, Qt.AlignmentFlag.AlignBottom)
        mod_card.add_widget_row(mp_wrap)

        self.step_combo = QComboBox()
        self.step_combo.addItem("80 ms · RTX 5080", 1)
        self.step_combo.addItem("160 ms · Fast", 2)
        self.step_combo.addItem("240 ms · Balanced", 3)
        self._compact_combo(self.step_combo, 195)
        self.step_combo.setMinimumWidth(165)
        self.step_combo.currentIndexChanged.connect(self._on_engine_tuning_changed)
        mod_card.add_row("GPU Step Latency", self.step_combo)

        self.lookahead_combo = QComboBox()
        self.lookahead_combo.addItem("80 ms · Fast", 8)
        self.lookahead_combo.addItem("160 ms · Standard", 16)
        self._compact_combo(self.lookahead_combo, 195)
        self.lookahead_combo.setMinimumWidth(165)
        self.lookahead_combo.currentIndexChanged.connect(self._on_engine_tuning_changed)
        mod_card.add_row("Model Lookahead", self.lookahead_combo)

        self.capture_block_combo = QComboBox()
        self.capture_block_combo.addItem("5 ms · Ultra-Low", 5)
        self.capture_block_combo.addItem("10 ms · Native", 10)
        self.capture_block_combo.addItem("25 ms · Relaxed", 25)
        self._compact_combo(self.capture_block_combo, 195)
        self.capture_block_combo.setMinimumWidth(165)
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
        col.addWidget(mod_card)

        # CAPTION FLOW & LAYOUT
        col.addWidget(make_section_header("Caption Flow & Layout"))
        flow_card = IOSCard()

        self.flow_combo = QComboBox()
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

        # SPEAKER ID
        col.addWidget(make_section_header("Speaker ID"))
        sp_card = IOSCard()

        self.sp_enable_switch = self._new_switch(self._on_speaker_changed)
        sp_card.add_row("Enable local Speaker ID", self.sp_enable_switch)

        self.sp_model_combo = QComboBox()
        self.sp_model_combo.addItem("ReDimNet2-B6 (GPU, sharpest)", "redimnet2_b6")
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
        self.sp_thresh_lbl = QLabel("0.48")
        sp_card.add_slider_row("Speaker Match", self.sp_thresh_lbl, self.sp_thresh_slider)

        sp_max_wrap = QWidget()
        sm_lay = QHBoxLayout(sp_max_wrap)
        sm_lay.setContentsMargins(0, 0, 0, 0)
        sm_lay.setSpacing(6)
        self.sp_max_spin = QSpinBox()
        self.sp_max_spin.setRange(2, 12)
        self.sp_max_spin.valueChanged.connect(self._on_speaker_changed)
        btn_reset_sp = QPushButton("Reset Session Speakers")
        btn_reset_sp.setObjectName("compactPillBtn")
        btn_reset_sp.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_reset_sp.clicked.connect(self.ctrl.reset_speakers)
        sm_lay.addWidget(self.sp_max_spin)
        sm_lay.addWidget(btn_reset_sp)
        sp_card.add_row("Max Speakers", sp_max_wrap)
        col.addWidget(sp_card)

        # VOCABULARY & SYSTEM
        col.addWidget(make_section_header("Vocabulary & System"))
        sys_card = IOSCard()

        vocab_wrap = QWidget()
        vl = QVBoxLayout(vocab_wrap)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(6)
        v_lbl = QLabel("Custom Vocab")
        v_lbl.setObjectName("iosRowTitle")
        self.vocab_edit = QPlainTextEdit()
        self.vocab_edit.setObjectName("iosMonoEdit")
        self.vocab_edit.setMaximumHeight(76)
        self.vocab_edit.setPlaceholderText("in video => NVIDIA\nantigravity => Antigravity")
        self.vocab_edit.textChanged.connect(self._on_vocab_changed)
        vl.addWidget(v_lbl)
        vl.addWidget(self.vocab_edit)
        sys_card.add_widget_row(vocab_wrap)

        self.visible_switch = self._new_switch(self._on_captions_changed)
        sys_card.add_row("Show overlay (Ctrl+Alt+H)", self.visible_switch)

        self.device_combo = QComboBox()
        self._compact_combo(self.device_combo, 230)
        self.device_combo.setMinimumWidth(195)
        self._populate_devices()
        self.device_combo.currentIndexChanged.connect(self._on_audio_changed)
        sys_card.add_row("Audio Output (WASAPI)", self.device_combo)

        self.provider_combo = QComboBox()
        self.provider_combo.addItem("GPU (RTX 5080 CUDA)", "cuda")
        self.provider_combo.addItem("CPU", "cpu")
        self._compact_combo(self.provider_combo, 230)
        self.provider_combo.setMinimumWidth(195)
        self.provider_combo.currentIndexChanged.connect(self._on_audio_changed)
        sys_card.add_row("Engine Provider", self.provider_combo)

        self.autostart_switch = self._new_switch(self._on_captions_changed)
        sys_card.add_row("Auto-start live captions on launch", self.autostart_switch)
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
        rec_btn_row.addWidget(self.btn_log_toggle, 1)
        rec_btn_row.addWidget(self.btn_save_as)
        rc_lay.addLayout(rec_btn_row)
        rec_card.add_widget_row(rec_ctrl)

        self.autosave_switch = self._new_switch(self._on_transcript_cfg_changed)
        rec_card.add_row("Auto-save every new session (.txt)", self.autosave_switch)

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

        self.transcript_view = QTextEdit()
        self.transcript_view.setObjectName("iosLiveLog")
        self.transcript_view.setReadOnly(True)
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
        if self._follow_log:
            self._scroll_timer.start()

    def _on_tab_changed(self, idx: int, _data=None) -> None:
        self.stack.setCurrentIndex(idx)
        if idx == 2 and self._follow_log:
            self._scroll_timer.start()

    def apply_theme(self, theme: str) -> None:
        pal = get_palette(theme)
        self.btn_theme.setText(theme)
        for sw in self._switches:
            sw.set_theme_colors(pal["primary"], pal["surface_highest"], pal["border_strong"])
        self.sync_transcript_view()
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

        # Extract device + badge cleanly from detail like "Listening: LG ULTRAGEAR+ ... (GPU 80ms+80ms, 10ms block + ResNet293)"
        device_txt = detail
        badge_txt = ""
        if detail.startswith("Listening: "):
            rest = detail[len("Listening: "):]
            if rest.endswith(")") and " (" in rest:
                idx = rest.rfind(" (")
                device_txt = rest[:idx].strip()
                badge_txt = rest[idx + 2 : -1].replace(" + ", " · ").strip()
            else:
                device_txt = rest
        elif state in ("off", "loading", "error"):
            if detail.startswith("GPU Unloaded"):
                badge_txt = "GPU Standby · 0 VRAM"
            else:
                cfg = self.ctrl.cfg
                step_ms = int(cfg.step_chunks) * 80
                look_ms = 80 if int(cfg.right_frames) < 12 else 160
                sp_part = ""
                if cfg.speaker_id_enabled:
                    sp = SpeakerDiarizer.short_model_tag(cfg.speaker_model)
                    sp_part = f" · {sp}"
                badge_txt = f"GPU {step_ms}ms+{look_ms}ms{sp_part}" if cfg.provider == "cuda" else f"CPU {step_ms}ms{sp_part}"

        self.status_badge.setText(badge_txt or "Ready")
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

    def _format_log_line_html(self, line: str) -> str:
        pal = get_palette(self.ctrl.cfg.ui_theme)
        muted = pal["text_muted"]
        fg = pal["text"]
        m = _LINE_RE.match(line)
        if m:
            ts, sp_label, body = m.group(1), m.group(2), m.group(3)
            sp_key = sp_label.rstrip(":")
            sp_hex = QColor(speaker_color(sp_key)).name()
            if self.ctrl.cfg.ui_theme == "Light":
                sp_hex = pal["primary"]
            return (
                f'<div style="margin-bottom:6px;">'
                f'<span style="color:{muted};">{html.escape(ts)}</span> '
                f'<span style="color:{sp_hex};font-weight:600;">{html.escape(sp_label)}</span> '
                f'<span style="color:{fg};">{html.escape(body)}</span></div>'
            )
        m2 = _TS_ONLY_RE.match(line)
        if m2:
            ts, body = m2.group(1), m2.group(2)
            return (
                f'<div style="margin-bottom:6px;">'
                f'<span style="color:{muted};">{html.escape(ts)}</span> '
                f'<span style="color:{fg};">{html.escape(body)}</span></div>'
            )
        return f'<div style="margin-bottom:6px;color:{fg};">{html.escape(line)}</div>'

    def _on_log_user_action(self, _action: int) -> None:
        if self._programmatic_scroll:
            return
        sb = self.transcript_view.verticalScrollBar()
        at_bottom = sb.sliderPosition() >= sb.maximum() - 12
        self._follow_log = at_bottom
        self.btn_jump_latest.setVisible((not at_bottom) and self._rendered_log_count > 0)
        QTimer.singleShot(0, self._sync_follow_from_scrollbar)

    def _on_log_slider_moved(self, pos: int) -> None:
        if self._programmatic_scroll:
            return
        sb = self.transcript_view.verticalScrollBar()
        at_bottom = pos >= sb.maximum() - 12
        self._follow_log = at_bottom
        self.btn_jump_latest.setVisible((not at_bottom) and self._rendered_log_count > 0)

    def _sync_follow_from_scrollbar(self) -> None:
        if self._programmatic_scroll:
            return
        sb = self.transcript_view.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 12
        self._follow_log = at_bottom
        self.btn_jump_latest.setVisible((not at_bottom) and self._rendered_log_count > 0)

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

    def append_transcript_lines(self, lines: list[str]) -> None:
        if not lines:
            return
        if self._rendered_log_count + len(lines) > self._max_log_lines + 50:
            self.sync_transcript_view()
            return
        sb = self.transcript_view.verticalScrollBar()
        saved_val = sb.value()
        self._programmatic_scroll = True
        try:
            cursor = self.transcript_view.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            for ln in lines:
                if self._rendered_log_count > 0:
                    cursor.insertBlock()
                cursor.insertHtml(self._format_log_line_html(ln))
                self._rendered_log_count += 1
            if self._follow_log:
                sb.setValue(sb.maximum())
            else:
                sb.setValue(min(saved_val, sb.maximum()))
        finally:
            self._programmatic_scroll = False
        if self._follow_log:
            self._scroll_timer.start()
        self.refresh_recording_status()

    def sync_transcript_view(self) -> None:
        sb = self.transcript_view.verticalScrollBar()
        saved_val = sb.value()
        visible = self.ctrl.transcript.tail_entries(self._max_log_lines)
        self._programmatic_scroll = True
        try:
            if not visible:
                self.transcript_view.clear()
                self._rendered_log_count = 0
                self._follow_log = True
                self.btn_jump_latest.setVisible(False)
            else:
                body = "".join(self._format_log_line_html(ln) for ln in visible)
                self.transcript_view.setHtml(body)
                self._rendered_log_count = len(visible)
                if self._follow_log:
                    sb.setValue(sb.maximum())
                else:
                    sb.setValue(min(saved_val, sb.maximum()))
        finally:
            self._programmatic_scroll = False
        if self._follow_log and self._rendered_log_count > 0:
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
        self.btn_text_color.set_color(cfg.text_color)
        self.btn_outline_color.set_color(cfg.outline_color)
        self.btn_bg_color.set_color(cfg.background_color)
        self.text_opacity_slider.setValue(int(cfg.text_opacity))
        self.text_opacity_lbl.setText(f"{int(cfg.text_opacity)}%")
        self.outline_stepper.setValue(float(cfg.outline_width))
        self.shadow_off_spin.setValue(float(cfg.shadow_offset))
        self.shadow_soft_spin.setValue(float(cfg.shadow_softness))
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
        if self.vocab_edit.toPlainText() != cfg.custom_vocab:
            self.vocab_edit.setPlainText(cfg.custom_vocab)

        self.visible_switch.set_checked_instant(bool(cfg.visible))
        self.autostart_switch.set_checked_instant(bool(cfg.autostart_live))
        idx_prov = self.provider_combo.findData(cfg.provider)
        if idx_prov >= 0:
            self.provider_combo.setCurrentIndex(idx_prov)
        idx_dev = self.device_combo.findData(cfg.device)
        if idx_dev >= 0:
            self.device_combo.setCurrentIndex(idx_dev)

        # Transcript tab
        self.autosave_switch.set_checked_instant(bool(cfg.transcript_autosave))
        self.dir_edit.setText(cfg.transcript_dir)
        self.copy_lines_spin.setValue(int(cfg.copy_lines_count))
        self.refresh_recording_status()
        self.refresh_speakers()

        # Header buttons & status
        running = self.ctrl.worker.running
        self.btn_toggle.setText(
            "Pause Captions (Ctrl+Alt+S)" if running else "Start Captions (Ctrl+Alt+S)"
        )
        can_unload = (not running) and self.ctrl.has_loaded_gpu_models()
        self.btn_unload_gpu.setVisible(can_unload)
        self.btn_lock.setText("Unlock Overlay" if cfg.locked else "Lock Click-Through")
        self.btn_theme.setText(cfg.ui_theme)
        self.set_status(self.ctrl.last_state, self.ctrl.last_status)

    # ------------------------------------------------------------------ Slots
    def _pick_color(self, field_name: str) -> None:
        cur = QColor(getattr(self.ctrl.cfg, field_name))
        picked = QColorDialog.getColor(cur, self, f"Select {field_name}")
        if picked.isValid():
            setattr(self.ctrl.cfg, field_name, picked.name(QColor.NameFormat.HexArgb).upper())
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
        cfg.background = str(self.bg_combo.currentData() or "none")
        cfg.bg_opacity = self.bg_opacity_slider.value()
        self.bg_opacity_lbl.setText(f"{cfg.bg_opacity}%")
        cfg.corner_radius = self.radius_spin.value()
        self.ctrl.apply_overlay_settings()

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
        self.ctrl.refiner.configure(
            provider=cfg.provider,
            model_kind=cfg.refiner_model,
            precision=cfg.refiner_precision,
        )
        gc.collect()
        self.refresh()

    def _on_captions_changed(self) -> None:
        if self._syncing:
            return
        cfg = self.ctrl.cfg
        cfg.refiner_enabled = self.refiner_switch.isChecked()
        cfg.overlay_polish_enabled = self.overlay_polish_switch.isChecked()
        if not cfg.refiner_enabled:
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
        self.ctrl.apply_overlay_settings()

    def _on_vocab_changed(self) -> None:
        if self._syncing:
            return
        self.ctrl.cfg.custom_vocab = self.vocab_edit.toPlainText()
        self.ctrl.apply_overlay_settings()

    def _on_speaker_changed(self) -> None:
        if self._syncing:
            return
        cfg = self.ctrl.cfg
        cfg.speaker_id_enabled = self.sp_enable_switch.isChecked()
        if not cfg.speaker_id_enabled:
            self.ctrl.diarizer.unload()
            gc.collect()
        cfg.speaker_use_vad = self.sp_vad_btn.isChecked()
        cfg.speaker_show_on_overlay = self.sp_overlay_btn.isChecked()
        cfg.speaker_colors_enabled = self.sp_colors_btn.isChecked()
        cfg.speaker_threshold = self.sp_thresh_slider.value() / 100.0
        self.sp_thresh_lbl.setText(f"{cfg.speaker_threshold:.2f}")
        cfg.speaker_max_count = self.sp_max_spin.value()
        self.ctrl.diarizer.configure(
            cfg.speaker_threshold,
            cfg.speaker_max_count,
            model_choice=cfg.speaker_model,
            provider=cfg.provider,
            use_vad=cfg.speaker_use_vad,
        )
        self.ctrl.apply_overlay_settings()

    def _on_audio_changed(self) -> None:
        if self._syncing:
            return
        cfg = self.ctrl.cfg
        cfg.device = str(self.device_combo.currentData() or "")
        cfg.provider = str(self.provider_combo.currentData() or "cuda")
        cfg.speaker_model = str(self.sp_model_combo.currentData() or "redimnet2_b6")
        self.ctrl.switch_models(reason="audio/model settings changed")

    def _on_transcript_cfg_changed(self) -> None:
        if self._syncing:
            return
        cfg = self.ctrl.cfg
        cfg.transcript_autosave = self.autosave_switch.isChecked()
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
