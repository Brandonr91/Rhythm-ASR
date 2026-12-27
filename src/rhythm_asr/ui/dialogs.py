"""Non-blocking PySide6 dialogs: SaveTranscriptDialog, PairApprovalDialog, CatchMeUpDialog."""

from __future__ import annotations

from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from PySide6.QtCore import (
    QObject,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from rhythm_asr.ui_theme import build_stylesheet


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


class PairApprovalDialog(QDialog):
    """Non-blocking, theme-matched Allow/Deny prompt for 1-click Web/PWA pairing."""

    def __init__(
        self,
        request_id: str,
        origin: str,
        ttl_s: int,
        on_decision: Callable[[str, bool], object],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.request_id = str(request_id)
        self._origin = str(origin)
        self._remaining = max(1, int(ttl_s))
        self._on_decision = on_decision
        self._resolved = False
        self._external_close = False

        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setWindowTitle("Rhythm-ASR - Allow Connection")
        self.setMinimumWidth(420)
        self.resize(445, 200)

        parsed = urlsplit(self._origin)
        host_label = parsed.netloc or self._origin

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(10)

        hdr = QLabel("Allow Rhythm-ASR Web to connect?")
        hdr.setObjectName("iosStatusTitle")
        lay.addWidget(hdr)

        body = QLabel(
            f"{host_label} wants to pair with Rhythm-ASR on this PC to view live captions, "
            "transcripts, and controls."
        )
        body.setObjectName("iosRowTitle")
        body.setTextFormat(Qt.TextFormat.PlainText)
        body.setWordWrap(True)
        body.setToolTip(self._origin)
        lay.addWidget(body)

        self._countdown_lbl = QLabel(f"Request expires in {self._remaining}s")
        self._countdown_lbl.setObjectName("iosRowSub")
        lay.addWidget(self._countdown_lbl)

        btns = QHBoxLayout()
        btns.setContentsMargins(0, 8, 0, 0)
        btns.setSpacing(8)
        btns.addStretch(1)

        btn_deny = QPushButton("Deny")
        btn_deny.setObjectName("compactPillBtn")
        btn_deny.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_deny.setAutoDefault(False)
        btn_deny.setDefault(False)
        btn_deny.clicked.connect(self._on_deny)

        btn_allow = QPushButton("Allow")
        btn_allow.setObjectName("compactPrimaryBtn")
        btn_allow.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_allow.setAutoDefault(False)
        btn_allow.setDefault(False)
        btn_allow.clicked.connect(self._on_allow)

        btns.addWidget(btn_deny)
        btns.addWidget(btn_allow)
        lay.addLayout(btns)
        btn_deny.setFocus()

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    def _emit_decision(self, approved: bool) -> None:
        if self._resolved:
            return
        self._resolved = True
        self._timer.stop()
        try:
            self._on_decision(self.request_id, approved)
        except Exception:
            pass

    def _on_allow(self) -> None:
        self._emit_decision(True)
        self.accept()

    def _on_deny(self) -> None:
        self._emit_decision(False)
        self.reject()

    def _on_tick(self) -> None:
        self._remaining -= 1
        if self._remaining <= 0:
            self.dismiss_silently()
            return
        self._countdown_lbl.setText(f"Request expires in {self._remaining}s")

    def dismiss_silently(self) -> None:
        self._resolved = True
        self._external_close = True
        self._timer.stop()
        self.close()

    def reject(self) -> None:
        if not self._resolved and not self._external_close:
            self._emit_decision(False)
        super().reject()

    def closeEvent(self, event) -> None:
        self._timer.stop()
        if not self._resolved and not self._external_close:
            self._emit_decision(False)
        super().closeEvent(event)


class _RecapSignals(QObject):
    status_text = Signal(int, str)
    token_arrived = Signal(int, str)
    run_done = Signal(int, str)
    run_error = Signal(int, str, bool)


class CatchMeUpDialog(QDialog):
    """Compact non-modal stay-on-top live recap popup triggered by Ctrl+Alt+R or tray."""

    def __init__(
        self,
        on_refresh: Callable[[], object],
        on_cancel: Callable[[], object],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_refresh = on_refresh
        self._on_cancel = on_cancel
        self._active_job_id = 0
        self._chunks: list[str] = []
        self._streaming = False
        self.signals = _RecapSignals(self)

        self.setModal(False)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setWindowTitle("Rhythm-ASR - Catch Me Up")
        self.setMinimumSize(420, 240)
        self.resize(520, 310)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(8)
        self._title_lbl = QLabel("Catch Me Up (Ctrl+Alt+R)")
        self._title_lbl.setObjectName("iosStatusTitle")
        top.addWidget(self._title_lbl, 1)
        lay.addLayout(top)

        self._status_lbl = QLabel("Ready")
        self._status_lbl.setObjectName("iosRowSub")
        self._status_lbl.setWordWrap(True)
        lay.addWidget(self._status_lbl)

        self._body = QPlainTextEdit()
        self._body.setReadOnly(True)
        self._body.setPlaceholderText("Streaming 3-bullet recap of recent speech...")
        self._body.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        lay.addWidget(self._body, 1)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self._btn_copy = QPushButton("Copy")
        self._btn_copy.setObjectName("compactPrimaryBtn")
        self._btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_copy.setEnabled(False)
        self._btn_copy.clicked.connect(self._copy_recap)

        self._btn_refresh = QPushButton("Refresh")
        self._btn_refresh.setObjectName("compactPillBtn")
        self._btn_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_refresh.clicked.connect(self._handle_refresh)

        self._btn_cancel = QPushButton("Cancel")
        self._btn_cancel.setObjectName("compactPillBtn")
        self._btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_cancel.setVisible(False)
        self._btn_cancel.clicked.connect(self._handle_cancel)

        btn_close = QPushButton("Close")
        btn_close.setObjectName("compactPillBtn")
        btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_close.clicked.connect(self.close)

        btns.addWidget(self._btn_copy)
        btns.addWidget(self._btn_refresh)
        btns.addWidget(self._btn_cancel)
        btns.addStretch(1)
        btns.addWidget(btn_close)
        lay.addLayout(btns)

        self.signals.status_text.connect(self._on_status)
        self.signals.token_arrived.connect(self._on_token)
        self.signals.run_done.connect(self._on_done)
        self.signals.run_error.connect(self._on_error)

    def apply_theme(self, theme_name: str) -> None:
        self.setStyleSheet(build_stylesheet(theme_name))

    def begin_job(self, job_id: int, window_min: int, status_msg: str) -> None:
        self._active_job_id = int(job_id)
        self._chunks.clear()
        self._streaming = True
        self._title_lbl.setText(f"Catch Me Up - Last {int(window_min)} min")
        self._status_lbl.setText(status_msg)
        self._body.setPlainText("")
        self._btn_copy.setEnabled(False)
        self._btn_cancel.setVisible(True)
        self._btn_refresh.setEnabled(False)

    def show_message(self, window_min: int, message: str) -> None:
        self._active_job_id += 1
        self._chunks.clear()
        self._streaming = False
        self._title_lbl.setText(f"Catch Me Up - Last {int(window_min)} min")
        self._status_lbl.setText("Unable to generate recap")
        self._body.setPlainText(message)
        self._btn_copy.setEnabled(False)
        self._btn_cancel.setVisible(False)
        self._btn_refresh.setEnabled(True)

    def _on_status(self, job_id: int, msg: str) -> None:
        if job_id != self._active_job_id:
            return
        self._status_lbl.setText(msg)

    def _on_token(self, job_id: int, tok: str) -> None:
        if job_id != self._active_job_id or not tok:
            return
        self._chunks.append(tok)
        sb = self._body.verticalScrollBar()
        was_near_bottom = sb.value() >= max(0, sb.maximum() - 16)
        cur = self._body.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        cur.insertText(tok)
        if was_near_bottom:
            sb.setValue(sb.maximum())
        if not self._btn_copy.isEnabled():
            self._btn_copy.setEnabled(True)

    def _on_done(self, job_id: int, md: str) -> None:
        if job_id != self._active_job_id:
            return
        self._streaming = False
        self._body.setPlainText((md or "".join(self._chunks)).strip())
        self._btn_copy.setEnabled(bool(self._body.toPlainText().strip()))
        self._btn_cancel.setVisible(False)
        self._btn_refresh.setEnabled(True)

    def _on_error(self, job_id: int, err: str, cancelled: bool) -> None:
        if job_id != self._active_job_id:
            return
        self._streaming = False
        self._btn_cancel.setVisible(False)
        self._btn_refresh.setEnabled(True)
        if cancelled:
            self._status_lbl.setText("Recap cancelled.")
        else:
            self._status_lbl.setText("Recap failed")
            if not self._chunks:
                self._body.setPlainText(err)

    def _copy_recap(self) -> None:
        text = self._body.toPlainText().strip()
        if not text:
            return
        QApplication.clipboard().setText(text)
        self._status_lbl.setText("Copied recap to clipboard.")

    def _handle_refresh(self) -> None:
        try:
            self._on_refresh()
        except Exception:
            pass

    def _handle_cancel(self) -> None:
        try:
            self._on_cancel()
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        if self._streaming:
            self._handle_cancel()
        super().closeEvent(event)
