"""Custom Stitch-faithful iOS PySide6 widgets: animated toggles, pill steppers, segmented bars, cards."""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, QSize, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class IOSToggleSwitch(QAbstractButton):
    """Animated iOS pill toggle switch (44x26 px) with 120 ms thumb transition."""

    def __init__(self, checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(44, 26)
        self._pos = 1.0 if checked else 0.0
        self._on_color = QColor("#0066CC")
        self._off_color = QColor("#31353D")
        self._border_color = QColor("#43474F")
        self._thumb_color = QColor("#FFFFFF")

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(120)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_val)
        self.toggled.connect(self._animate_to)

    def set_theme_colors(self, on_hex: str, off_hex: str, border_hex: str) -> None:
        self._on_color = QColor(on_hex)
        self._off_color = QColor(off_hex)
        self._border_color = QColor(border_hex)
        self.update()

    def setChecked(self, checked: bool) -> None:  # noqa: N802
        super().setChecked(checked)
        if not self.isVisible():
            if hasattr(self, "_anim"):
                self._anim.stop()
            self._pos = 1.0 if checked else 0.0
            self.update()

    def set_checked_instant(self, checked: bool) -> None:
        if self.isChecked() == checked:
            return
        self._anim.stop()
        super().setChecked(checked)
        self._pos = 1.0 if checked else 0.0
        self.update()

    def _animate_to(self, checked: bool) -> None:
        if not self.isVisible():
            self._anim.stop()
            self._pos = 1.0 if checked else 0.0
            self.update()
            return
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def _on_anim_val(self, val) -> None:
        self._pos = float(val)
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(44, 26)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        r = h / 2.0

        # Blend off -> on track color smoothly
        t = self._pos
        c0, c1 = self._off_color, self._on_color
        track = QColor(
            int(c0.red() + (c1.red() - c0.red()) * t),
            int(c0.green() + (c1.green() - c0.green()) * t),
            int(c0.blue() + (c1.blue() - c0.blue()) * t),
        )
        if not self.isEnabled():
            track.setAlpha(110)

        p.setBrush(track)
        p.setPen(QPen(self._border_color if t < 0.5 else track, 1.0))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), r, r)

        margin = 3.0
        knob_d = h - 2.0 * margin
        knob_x = margin + t * (w - knob_d - 2.0 * margin)
        knob_rect = QRectF(knob_x, margin, knob_d, knob_d)

        # Subtle drop shadow under thumb
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 50))
        p.drawEllipse(knob_rect.translated(0.0, 1.0))

        p.setBrush(self._thumb_color)
        p.drawEllipse(knob_rect)
        p.end()


class IOSStepper(QFrame):
    """Pill stepper (-  32 px  +) matching Stitch Look & Layout controls."""

    valueChanged = Signal(float)

    def __init__(
        self,
        minimum: float = 0.0,
        maximum: float = 100.0,
        step: float = 1.0,
        decimals: int = 0,
        prefix: str = "",
        suffix: str = "",
        value: float = 0.0,
        min_label_width: int = 56,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("iosStepper")
        self._min = float(minimum)
        self._max = float(maximum)
        self._step = float(step)
        self._decimals = int(decimals)
        self._prefix = prefix
        self._suffix = suffix
        self._value = self._clamp(value)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 3, 4, 3)
        lay.setSpacing(6)

        self.btn_dec = QPushButton("-")
        self.btn_dec.setObjectName("stepperBtn")
        self.btn_dec.setFixedSize(22, 22)
        self.btn_dec.setAutoRepeat(True)
        self.btn_dec.setAutoRepeatDelay(300)
        self.btn_dec.setAutoRepeatInterval(75)
        self.btn_dec.clicked.connect(lambda: self._bump(-self._step))

        self.lbl_val = QLabel()
        self.lbl_val.setObjectName("stepperVal")
        self.lbl_val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_val.setMinimumWidth(min_label_width)

        self.btn_inc = QPushButton("+")
        self.btn_inc.setObjectName("stepperBtn")
        self.btn_inc.setFixedSize(22, 22)
        self.btn_inc.setAutoRepeat(True)
        self.btn_inc.setAutoRepeatDelay(300)
        self.btn_inc.setAutoRepeatInterval(75)
        self.btn_inc.clicked.connect(lambda: self._bump(self._step))

        lay.addWidget(self.btn_dec)
        lay.addWidget(self.lbl_val)
        lay.addWidget(self.btn_inc)
        self._refresh_text()

    def _clamp(self, v: float) -> float:
        clamped = max(self._min, min(self._max, float(v)))
        return round(clamped, self._decimals) if self._decimals > 0 else float(round(clamped))

    def _refresh_text(self) -> None:
        if self._decimals == 0:
            body = f"{int(round(self._value))}"
        else:
            body = f"{self._value:.{self._decimals}f}"
        self.lbl_val.setText(f"{self._prefix}{body}{self._suffix}")

    def _bump(self, delta: float) -> None:
        self.setValue(self._value + delta)

    def value(self) -> float:
        return self._value

    def intValue(self) -> int:  # noqa: N802
        return int(round(self._value))

    def setValue(self, val: float) -> None:  # noqa: N802
        new_val = self._clamp(val)
        if new_val != self._value:
            self._value = new_val
            self._refresh_text()
            self.valueChanged.emit(self._value)
        else:
            self._refresh_text()

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = self._step if event.angleDelta().y() > 0 else -self._step
        self._bump(delta)
        event.accept()


class IOSSegmentedControl(QFrame):
    """Full-pill iOS segmented bar used for top tabs (Look | Captions & Audio | Transcript) and Alignment."""

    changed = Signal(int, object)

    def __init__(self, compact: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("iosSegmentCompact" if compact else "iosSegmentBar")
        self._compact = compact
        self._buttons: list[QPushButton] = []
        self._data: list[object] = []
        self._current = 0

        self._lay = QHBoxLayout(self)
        self._lay.setContentsMargins(3, 3, 3, 3)
        self._lay.setSpacing(3)

    def add_segment(self, label: str, data: object = None) -> int:
        idx = len(self._buttons)
        btn = QPushButton(label)
        btn.setObjectName("iosSegBtnCompact" if self._compact else "iosSegBtn")
        btn.setCheckable(True)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        btn.clicked.connect(lambda _=False, i=idx: self.set_current_index(i, emit=True))
        self._buttons.append(btn)
        self._data.append(label if data is None else data)
        self._lay.addWidget(btn)
        if idx == 0:
            btn.setChecked(True)
        return idx

    def current_index(self) -> int:
        return self._current

    def current_data(self) -> object:
        return self._data[self._current] if self._data else None

    def set_current_index(self, idx: int, emit: bool = False) -> None:
        if not self._buttons:
            return
        idx = max(0, min(len(self._buttons) - 1, int(idx)))
        changed = idx != self._current
        self._current = idx
        for i, btn in enumerate(self._buttons):
            btn.setChecked(i == idx)
        if emit and changed:
            self.changed.emit(idx, self._data[idx])

    def set_current_data(self, data: object) -> None:
        for i, d in enumerate(self._data):
            if d == data:
                self.set_current_index(i, emit=False)
                return


class IOSPillToggle(QPushButton):
    """Rounded pill toggle button (solid blue for Bold/Italic/CAPS, soft blue tint for Speaker flags)."""

    def __init__(self, label: str, tint: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(label, parent)
        self.setObjectName("iosPillTint" if tint else "iosPillSolid")
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)


class IOSColorChip(QPushButton):
    """Pill color swatch button with circular color indicator + mono hex label."""

    def __init__(self, prefix: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("iosColorChip")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._prefix = prefix
        self._hex = "#FFFFFF"
        self.set_color("#FFFFFF")

    def set_color(self, hex_color: str) -> None:
        c = QColor(hex_color)
        self._hex = c.name().upper()
        pm = QPixmap(14, 14)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setBrush(c)
        p.setPen(QPen(QColor(255, 255, 255, 110), 1.2))
        p.drawEllipse(QRectF(1.0, 1.0, 12.0, 12.0))
        p.end()
        self.setIcon(QIcon(pm))
        self.setIconSize(QSize(14, 14))
        self.setText(f"{self._prefix}{self._hex}")


class StatusDot(QWidget):
    """Crisp circular status indicator dot (green/amber/red/gray)."""

    def __init__(self, color_hex: str = "#7AE59B", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = QColor(color_hex)
        self.setFixedSize(10, 10)

    def set_color(self, color_hex: str) -> None:
        self._color = QColor(color_hex)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._color)
        p.drawEllipse(QRectF(0.5, 0.5, 9.0, 9.0))
        p.end()


def make_section_header(text: str) -> QLabel:
    lbl = QLabel(text.upper())
    lbl.setObjectName("iosSectionHeader")
    return lbl


def make_divider() -> QFrame:
    line = QFrame()
    line.setObjectName("iosDivider")
    line.setFrameShape(QFrame.Shape.HLine)
    line.setFixedHeight(1)
    return line


class IOSCard(QFrame):
    """Grouped inset iOS settings card with automatic 1 px hairline dividers between rows."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("iosCard")
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(0)
        self._count = 0

    def add_widget_row(self, widget: QWidget, pad_x: int = 14, pad_y: int = 10) -> QWidget:
        if self._count > 0:
            self._lay.addWidget(make_divider())
        holder = QWidget()
        holder.setObjectName("iosRowHolder")
        lay = QVBoxLayout(holder)
        lay.setContentsMargins(pad_x, pad_y, pad_x, pad_y)
        lay.setSpacing(6)
        lay.addWidget(widget)
        self._lay.addWidget(holder)
        self._count += 1
        return holder

    def add_row(
        self,
        title: str,
        right_widget: QWidget,
        subtitle: str = "",
        pad_x: int = 14,
        pad_y: int = 10,
    ) -> tuple[QLabel, QLabel | None]:
        if self._count > 0:
            self._lay.addWidget(make_divider())
        holder = QWidget()
        holder.setObjectName("iosRowHolder")
        row = QHBoxLayout(holder)
        row.setContentsMargins(pad_x, pad_y, pad_x, pad_y)
        row.setSpacing(10)

        left_box = QVBoxLayout()
        left_box.setContentsMargins(0, 0, 0, 0)
        left_box.setSpacing(2)
        title_lbl = QLabel(title)
        title_lbl.setObjectName("iosRowTitle")
        left_box.addWidget(title_lbl)

        sub_lbl: QLabel | None = None
        if subtitle:
            sub_lbl = QLabel(subtitle)
            sub_lbl.setObjectName("iosRowSub")
            sub_lbl.setWordWrap(True)
            left_box.addWidget(sub_lbl)

        row.addLayout(left_box, 1)
        row.addWidget(right_widget, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._lay.addWidget(holder)
        self._count += 1
        return title_lbl, sub_lbl

    def add_slider_row(
        self,
        title: str,
        value_label: QLabel,
        slider: QWidget,
        pad_x: int = 14,
        pad_y: int = 10,
    ) -> None:
        if self._count > 0:
            self._lay.addWidget(make_divider())
        holder = QWidget()
        holder.setObjectName("iosRowHolder")
        col = QVBoxLayout(holder)
        col.setContentsMargins(pad_x, pad_y, pad_x, pad_y)
        col.setSpacing(6)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        t_lbl = QLabel(title)
        t_lbl.setObjectName("iosRowTitle")
        value_label.setObjectName("iosMonoMuted")
        top.addWidget(t_lbl)
        top.addStretch(1)
        top.addWidget(value_label)

        col.addLayout(top)
        col.addWidget(slider)
        self._lay.addWidget(holder)
        self._count += 1


def make_vector_icon(kind: str, color_hex: str = "#F2F4FA", size: int = 16) -> QIcon:
    """Render crisp anti-aliased vector icons matching Stitch Material Symbols."""
    dpr = 2
    px = size * dpr
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    c = QColor(color_hex)
    pen = QPen(c, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    s = float(size)
    cx, cy = s / 2.0, s / 2.0

    if kind == "locate":
        r = s * 0.28
        p.drawEllipse(QPointF(cx, cy), r, r)
        p.setBrush(c)
        p.drawEllipse(QPointF(cx, cy), s * 0.08, s * 0.08)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawLine(QPointF(cx, s * 0.08), QPointF(cx, cy - r))
        p.drawLine(QPointF(cx, cy + r), QPointF(cx, s * 0.92))
        p.drawLine(QPointF(s * 0.08, cy), QPointF(cx - r, cy))
        p.drawLine(QPointF(cx + r, cy), QPointF(s * 0.92, cy))
    elif kind == "test":
        p.drawRoundedRect(QRectF(s * 0.12, s * 0.22, s * 0.76, s * 0.56), 2.5, 2.5)
        p.drawLine(QPointF(s * 0.26, s * 0.45), QPointF(s * 0.52, s * 0.45))
        p.drawLine(QPointF(s * 0.62, s * 0.45), QPointF(s * 0.74, s * 0.45))
        p.drawLine(QPointF(s * 0.26, s * 0.62), QPointF(s * 0.38, s * 0.62))
        p.drawLine(QPointF(s * 0.48, s * 0.62), QPointF(s * 0.74, s * 0.62))
    elif kind in ("lock", "lock_open"):
        p.drawRoundedRect(QRectF(s * 0.22, s * 0.46, s * 0.56, s * 0.42), 2.2, 2.2)
        path = QPainterPath()
        if kind == "lock":
            path.moveTo(s * 0.34, s * 0.46)
            path.lineTo(s * 0.34, s * 0.32)
            path.arcTo(QRectF(s * 0.34, s * 0.16, s * 0.32, s * 0.32), 180, -180)
            path.lineTo(s * 0.66, s * 0.46)
        else:
            path.moveTo(s * 0.34, s * 0.46)
            path.lineTo(s * 0.34, s * 0.30)
            path.arcTo(QRectF(s * 0.34, s * 0.14, s * 0.32, s * 0.30), 180, -155)
        p.drawPath(path)
    elif kind == "snap":
        p.drawLine(QPointF(cx, s * 0.16), QPointF(cx, s * 0.66))
        p.drawLine(QPointF(cx - s * 0.20, s * 0.48), QPointF(cx, s * 0.66))
        p.drawLine(QPointF(cx + s * 0.20, s * 0.48), QPointF(cx, s * 0.66))
        p.drawLine(QPointF(s * 0.20, s * 0.84), QPointF(s * 0.80, s * 0.84))
    elif kind == "pause_circle":
        p.drawEllipse(QPointF(cx, cy), s * 0.40, s * 0.40)
        p.drawLine(QPointF(cx - s * 0.12, cy - s * 0.15), QPointF(cx - s * 0.12, cy + s * 0.15))
        p.drawLine(QPointF(cx + s * 0.12, cy - s * 0.15), QPointF(cx + s * 0.12, cy + s * 0.15))
    elif kind == "play_circle":
        p.drawEllipse(QPointF(cx, cy), s * 0.40, s * 0.40)
        tri = QPainterPath()
        tri.moveTo(cx - s * 0.09, cy - s * 0.16)
        tri.lineTo(cx + s * 0.18, cy)
        tri.lineTo(cx - s * 0.09, cy + s * 0.16)
        tri.closeSubpath()
        p.setBrush(c)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPath(tri)

    p.end()
    return QIcon(pm)


class IOSQuickActionButton(QToolButton):
    """Vertical icon-above-label quick action tile matching Stitch 4-column header bar."""

    def __init__(self, label: str, icon_kind: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("iosQuickTile")
        self._icon_kind = icon_kind
        self._color_hex = "#F2F4FA"
        self.setText(label)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.setIconSize(QSize(16, 16))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(48)
        self._refresh_icon()

    def set_icon_kind(self, kind: str) -> None:
        if kind != self._icon_kind:
            self._icon_kind = kind
            self._refresh_icon()

    def set_theme_color(self, color_hex: str) -> None:
        self._color_hex = color_hex
        self._refresh_icon()

    def _refresh_icon(self) -> None:
        self.setIcon(make_vector_icon(self._icon_kind, self._color_hex, size=16))


class _DisclosureHeaderButton(QPushButton):
    """QPushButton whose sizeHint delegates to its child layout so stacked labels never clip."""

    def __init__(self, min_h: int = 42, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._min_h = int(min_h)

    def sizeHint(self) -> QSize:  # noqa: N802
        lay = self.layout()
        if lay is not None:
            sh = lay.sizeHint()
            return QSize(sh.width(), max(self._min_h, sh.height()))
        return super().sizeHint()

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        lay = self.layout()
        if lay is not None:
            sh = lay.minimumSize()
            return QSize(sh.width(), max(self._min_h, sh.height()))
        return super().minimumSizeHint()


class IOSDisclosureSection(QWidget):
    """Collapsible iOS disclosure row (Title + summary + chevron) expanding inline content."""

    toggled = Signal(bool)

    def __init__(
        self,
        title: str,
        summary: str = "",
        stacked_summary: bool = True,
        expanded: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._expanded = bool(expanded)
        self._stacked = bool(stacked_summary)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.header_btn = _DisclosureHeaderButton(min_h=54 if self._stacked else 42)
        self.header_btn.setObjectName("iosDisclosureBtn")
        self.header_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header_btn.clicked.connect(self.toggle)

        h_lay = QHBoxLayout(self.header_btn)
        h_lay.setContentsMargins(14, 10, 14, 10)
        h_lay.setSpacing(8)

        if self._stacked:
            left = QVBoxLayout()
            left.setContentsMargins(0, 0, 0, 0)
            left.setSpacing(2)
            self.title_lbl = QLabel(title)
            self.title_lbl.setObjectName("iosRowTitle")
            self.summary_lbl = QLabel(summary)
            self.summary_lbl.setObjectName("iosRowSub")
            left.addWidget(self.title_lbl)
            left.addWidget(self.summary_lbl)
            h_lay.addLayout(left, 1)
        else:
            self.title_lbl = QLabel(title)
            self.title_lbl.setObjectName("iosRowTitle")
            self.summary_lbl = QLabel(summary)
            self.summary_lbl.setObjectName("iosMonoMuted")
            self.summary_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            h_lay.addWidget(self.title_lbl)
            h_lay.addWidget(self.summary_lbl, 1)

        self.chev_lbl = QLabel("⌄" if self._expanded else "›")
        self.chev_lbl.setObjectName("iosChevron")
        h_lay.addWidget(self.chev_lbl, 0, Qt.AlignmentFlag.AlignVCenter)
        outer.addWidget(self.header_btn)

        self.body_wrap = QWidget()
        self.body_wrap.setObjectName("iosDisclosureBody")
        self.body_lay = QVBoxLayout(self.body_wrap)
        self.body_lay.setContentsMargins(14, 4, 14, 10)
        self.body_lay.setSpacing(8)
        self.body_wrap.setVisible(self._expanded)
        outer.addWidget(self.body_wrap)

    def set_summary(self, text: str) -> None:
        self.summary_lbl.setText(text)

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self.body_wrap.setVisible(expanded)
        self.chev_lbl.setText("⌄" if expanded else "›")
        self.toggled.emit(expanded)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)
