"""DPI-aware click-through transparent CaptionOverlay widget and cached text renderer."""

from __future__ import annotations

import ctypes
import math
import sys
from collections import OrderedDict

import numpy as np
from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QMenu, QWidget

from rhythm_asr.gui_config import OverlayConfig
from rhythm_asr.speaker_id import speaker_color
from rhythm_asr.text_format import (
    DisplayLine,
    HighlightSpan,
    KeywordWatchMatcher,
    compute_overlay_highlights,
)


def _make_font(cfg: OverlayConfig, scale: float = 1.0) -> QFont:
    font = QFont(cfg.font_family)
    px = max(11, int(round(int(cfg.font_size) * float(scale))))
    font.setPixelSize(px)
    font.setBold(cfg.bold)
    font.setItalic(cfg.italic)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return font


def _effect_margin(cfg: OverlayConfig) -> float:
    return cfg.outline_width + max(0.0, cfg.shadow_offset) + cfg.shadow_softness * 1.5 + 4.0


def _gaussian_blur_alpha(alpha_2d: np.ndarray, sigma_px: float) -> np.ndarray:
    """Fast separable 1D Gaussian blur over a float32 HxW alpha mask (zero extra deps)."""
    if sigma_px <= 0.25:
        return alpha_2d
    radius = max(1, min(18, int(math.ceil(sigma_px * 2.5))))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (xs / float(sigma_px)) ** 2)
    kernel /= float(kernel.sum())

    h, w = alpha_2d.shape
    pad_x = np.pad(alpha_2d, ((0, 0), (radius, radius)), mode="constant")
    tmp = np.zeros((h, w), dtype=np.float32)
    for idx, weight in enumerate(kernel):
        tmp += float(weight) * pad_x[:, idx : idx + w]

    pad_y = np.pad(tmp, ((radius, radius), (0, 0)), mode="constant")
    out = np.zeros((h, w), dtype=np.float32)
    for idx, weight in enumerate(kernel):
        out += float(weight) * pad_y[idx : idx + h, :]
    return out


def _block_height(cfg: OverlayConfig) -> int:
    fm = QFontMetricsF(_make_font(cfg))
    tr_view = str(getattr(cfg, "translation_view", "per_turn") or "per_turn").strip().lower()
    min_lines = (
        2
        if (getattr(cfg, "dual_subtitles_enabled", False) and tr_view in ("per_turn", "split_docs"))
        else 1
    )
    lines = max(min_lines, int(cfg.max_lines))
    return int(
        fm.height()
        + (lines - 1) * fm.height() * cfg.line_spacing
        + 2 * cfg.padding_y
        + 2 * _effect_margin(cfg)
        + 16
    )


def _make_anim(parent: QObject, duration: int, on_val) -> QVariantAnimation:
    anim = QVariantAnimation(parent)
    anim.setDuration(max(1, duration))
    anim.setEasingCurve(QEasingCurve.Type.OutCubic)
    anim.valueChanged.connect(on_val)
    return anim


class CaptionOverlay(QWidget):
    """Frameless, transparent OLED-friendly overlay with smooth fade, roll-up, and speaker colors."""

    geometry_changed = Signal(int, int, int)
    font_size_changed = Signal(int)
    settings_requested = Signal()
    lock_toggled = Signal(bool)

    EDGE = 14
    MIN_WIDTH = 240
    FADE_IN_MS = 110
    SCROLL_MS = 160

    def __init__(self, cfg: OverlayConfig) -> None:
        super().__init__(None)
        self.cfg = cfg
        self.lines: list[DisplayLine] = []
        self._outgoing: DisplayLine | None = None
        self._opacity: float = 1.0
        self._scroll: float = 0.0
        self.guide_text: str = ""
        self._hover = False
        self._flash_guide = False
        self._drag: tuple[str, QPoint, QRect] | None = None
        self._line_cache: OrderedDict[tuple, tuple[QPixmap, float, float]] = OrderedDict()
        self._line_cache_max = 48
        self._cached_font: QFont | None = None
        self._cached_fm: QFontMetricsF | None = None
        self._highlight_kw_matcher: KeywordWatchMatcher | None = None
        self._highlight_vocab_terms: frozenset[str] = frozenset()

        self.setWindowTitle("Rhythm-ASR Overlay")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setMouseTracking(True)

        self._fade_anim = _make_anim(self, 180, self._on_fade_val)
        self._fade_anim.finished.connect(self._on_fade_done)
        self._scroll_anim = _make_anim(self, self.SCROLL_MS, self._on_scroll_val)
        self._scroll_anim.finished.connect(self._on_scroll_done)

        self._flash_timer = QTimer(self, singleShot=True, timeout=self._end_flash)
        self._hover_poll = QTimer(self, interval=150, timeout=self._poll_hover)
        self._topmost_timer = QTimer(self, interval=2000, timeout=self._keep_topmost)

        self.apply_config(initial=True)

    def set_highlight_sources(
        self,
        keyword_matcher: KeywordWatchMatcher | None,
        vocab_terms: frozenset[str],
    ) -> None:
        if keyword_matcher is self._highlight_kw_matcher and vocab_terms == self._highlight_vocab_terms:
            return
        self._highlight_kw_matcher = keyword_matcher
        self._highlight_vocab_terms = vocab_terms
        self._line_cache.clear()
        self.update()

    def stop_timers(self) -> None:
        self._hover_poll.stop()
        self._topmost_timer.stop()
        self._flash_timer.stop()
        self._fade_anim.stop()
        self._scroll_anim.stop()

    def make_fits_fn(self, *, scale: float = 1.0):
        if scale < 0.99:
            fm = getattr(self, "_cached_tr_fm", None) or QFontMetricsF(_make_font(self.cfg, scale=scale))
        else:
            fm = self._cached_fm or QFontMetricsF(_make_font(self.cfg))
        avail = max(120.0, float(self.width()) - 2.0 * (_effect_margin(self.cfg) + self.cfg.padding_x))
        upper = self.cfg.uppercase
        return lambda text: fm.horizontalAdvance(text.upper() if upper else text) <= avail

    def set_lines(self, lines: list[DisplayLine]) -> None:
        fading_out = (
            self._fade_anim.state() == QVariantAnimation.State.Running
            and self._fade_anim.endValue() == 0.0
        )
        if not lines:
            if self.lines and self.cfg.fade_ms > 0:
                if not fading_out:
                    self._start_fade(self._opacity, 0.0, self.cfg.fade_ms)
                return
            self.lines = []
            self._outgoing = None
            self.update()
            return

        if lines == self.lines and not fading_out:
            return

        appearing = (not self.lines) or fading_out
        old = self.lines
        self.lines = list(lines)

        if appearing:
            self._outgoing = None
            self._scroll_anim.stop()
            self._scroll = 0.0
            self._start_fade(0.0 if not old else self._opacity, 1.0, self.FADE_IN_MS)
        else:
            self._fade_anim.stop()
            self._opacity = 1.0
            if self.cfg.animate_rollup and self.cfg.flow_mode == "rollup" and self._did_roll(old, self.lines):
                self._outgoing = old[0]
                self._scroll_anim.stop()
                self._scroll_anim.setStartValue(1.0)
                self._scroll_anim.setEndValue(0.0)
                self._scroll_anim.start()
        self.update()

    @staticmethod
    def _did_roll(old: list[DisplayLine], new: list[DisplayLine]) -> bool:
        if not old or not new or old[0].full_text == new[0].full_text:
            return False
        if len(old) >= 2:
            return new[0].full_text == old[1].full_text
        return not new[0].full_text.startswith(old[0].full_text)

    def _start_fade(self, start: float, end: float, ms: int) -> None:
        self._fade_anim.stop()
        self._fade_anim.setDuration(max(1, int(ms)))
        self._fade_anim.setStartValue(float(start))
        self._fade_anim.setEndValue(float(end))
        self._opacity = float(start)
        self._fade_anim.start()

    def _on_fade_val(self, val) -> None:
        self._opacity = float(val)
        self.update()

    def _on_fade_done(self) -> None:
        if self._opacity <= 0.0:
            self.lines = []
            self._outgoing = None
            self._opacity = 1.0
            self.update()

    def _on_scroll_val(self, val) -> None:
        self._scroll = float(val)
        self.update()

    def _on_scroll_done(self) -> None:
        self._outgoing = None
        self._scroll = 0.0
        self.update()

    def flash_guide(self, text: str = "Rhythm-ASR: drag to move, drag edges to resize", ms: int = 5000) -> None:
        self.guide_text = text
        self._flash_guide = True
        self._flash_timer.start(ms)
        self.update()

    def _end_flash(self) -> None:
        self._flash_guide = False
        self.update()

    def snap_bottom_center(self) -> None:
        self.cfg.x = None
        self.cfg.y = None
        self.apply_config(initial=True)
        self.geometry_changed.emit(self.x(), self.y(), self.width())

    def apply_config(self, initial: bool = False) -> None:
        self._line_cache.clear()
        self._cached_font = _make_font(self.cfg)
        self._cached_fm = QFontMetricsF(self._cached_font)
        self._cached_tr_font = _make_font(self.cfg, scale=0.86)
        self._cached_tr_fm = QFontMetricsF(self._cached_tr_font)
        w = max(self.MIN_WIDTH, int(self.cfg.width))
        h = _block_height(self.cfg)
        if self.cfg.x is None or self.cfg.y is None or not self._on_any_screen(self.cfg.x, self.cfg.y, w, h):
            screen = QGuiApplication.primaryScreen().availableGeometry()
            x = screen.center().x() - w // 2
            y = screen.bottom() - h - int(screen.height() * 0.06)
        elif initial:
            x, y = int(self.cfg.x), int(self.cfg.y)
        else:
            x = self.x()
            y = self.geometry().bottom() + 1 - h
        self.setGeometry(x, y, w, h)
        self.setVisible(self.cfg.visible)
        self._apply_lock()
        if self.cfg.visible:
            if not self._topmost_timer.isActive():
                self._topmost_timer.start()
        else:
            self._topmost_timer.stop()
            self._hover_poll.stop()
            self._hover = False
        self.update()

    @staticmethod
    def _on_any_screen(x: int, y: int, w: int, h: int) -> bool:
        target = QRect(x, y, w, h)
        return any(s.geometry().intersects(target) for s in QGuiApplication.screens())

    def _apply_lock(self) -> None:
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, self.cfg.locked)
        if was_visible:
            self.show()
        if self.cfg.locked or not self.cfg.visible:
            self._hover_poll.stop()
            if self._hover:
                self._hover = False
                self.update()
        elif not self._hover_poll.isActive():
            self._hover_poll.start()
        if sys.platform == "win32":
            try:
                hwnd = int(self.winId())
                GWL_EXSTYLE = -20
                WS_EX_TRANSPARENT = 0x00000020
                WS_EX_LAYERED = 0x00080000
                user32 = ctypes.windll.user32
                style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
                if self.cfg.locked:
                    style |= WS_EX_TRANSPARENT | WS_EX_LAYERED
                else:
                    style &= ~WS_EX_TRANSPARENT
                user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
            except Exception:
                pass

    def _keep_topmost(self) -> None:
        if not self.isVisible() or sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            HWND_TOPMOST = -1
            FLAGS = 0x0001 | 0x0002 | 0x0010
            ctypes.windll.user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, FLAGS)
        except Exception:
            pass

    def _poll_hover(self) -> None:
        if not self.isVisible() or self._drag is not None:
            return
        hover = (not self.cfg.locked) and self.frameGeometry().contains(QCursor.pos())
        if hover != self._hover:
            self._hover = hover
            self.update()

    def _hit_mode(self, pos: QPoint) -> str:
        if pos.x() <= self.EDGE:
            return "left"
        if pos.x() >= self.width() - self.EDGE:
            return "right"
        return "move"

    def mousePressEvent(self, event) -> None:
        if self.cfg.locked:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            mode = self._hit_mode(event.position().toPoint())
            self._drag = (mode, event.globalPosition().toPoint(), self.geometry())
            event.accept()
        elif event.button() == Qt.MouseButton.RightButton:
            menu = QMenu(self)
            menu.addAction("Open Settings...", self.settings_requested.emit)
            menu.addAction("Lock click-through (Ctrl+Alt+L)", lambda: self.lock_toggled.emit(True))
            menu.addAction("Snap to bottom center", self.snap_bottom_center)
            menu.exec(event.globalPosition().toPoint())

    def mouseDoubleClickEvent(self, event) -> None:
        if not self.cfg.locked and event.button() == Qt.MouseButton.LeftButton:
            self.snap_bottom_center()

    def mouseMoveEvent(self, event) -> None:
        if self.cfg.locked:
            return
        if self._drag is None:
            mode = self._hit_mode(event.position().toPoint())
            self.setCursor(
                Qt.CursorShape.SizeHorCursor if mode in ("left", "right") else Qt.CursorShape.SizeAllCursor
            )
            return
        mode, origin, start_geo = self._drag
        delta = event.globalPosition().toPoint() - origin
        if mode == "move":
            self.move(start_geo.x() + delta.x(), start_geo.y() + delta.y())
        elif mode == "right":
            new_w = max(self.MIN_WIDTH, start_geo.width() + delta.x())
            self.setGeometry(start_geo.x(), start_geo.y(), new_w, start_geo.height())
        elif mode == "left":
            new_w = max(self.MIN_WIDTH, start_geo.width() - delta.x())
            new_x = start_geo.right() + 1 - new_w
            self.setGeometry(new_x, start_geo.y(), new_w, start_geo.height())
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is not None:
            self._drag = None
            self.cfg.x, self.cfg.y, self.cfg.width = self.x(), self.y(), self.width()
            self.geometry_changed.emit(self.x(), self.y(), self.width())

    def wheelEvent(self, event) -> None:
        if self.cfg.locked:
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            step = 2 if event.angleDelta().y() > 0 else -2
            new_size = max(16, min(96, int(self.cfg.font_size) + step))
            if new_size != self.cfg.font_size:
                self.cfg.font_size = new_size
                self.apply_config()
                self.font_size_changed.emit(new_size)
            event.accept()

    def paintEvent(self, _event) -> None:
        show_frame = self._flash_guide or (self._hover and not self.cfg.locked)
        if not self.lines and not show_frame:
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        rect = QRectF(self.rect())

        if show_frame:
            pen = QPen(QColor("#B0EAEAEA"), 1.5, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(QColor("#24000000"))
            p.drawRoundedRect(rect.adjusted(2, 2, -2, -2), 8, 8)
            if not self.lines:
                p.setFont(QFont("Segoe UI", 13))
                p.setPen(QColor("#D0EAEAEA"))
                msg = self.guide_text or "Rhythm-ASR (drag to move, drag edges to resize, Ctrl+Wheel font)"
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, msg)
                p.end()
                return

        if not self.lines:
            p.end()
            return

        base_opacity = self._opacity * max(0.3, min(1.0, self.cfg.text_opacity / 100.0))
        if self._outgoing and self._scroll > 0.0:
            p.save()
            p.setClipRect(rect)
            self._paint_lines(
                p,
                rect,
                [self._outgoing],
                base_opacity * self._scroll * self._scroll,
                (self._scroll - 1.0) - (len(self.lines) - 1),
                is_live_block=False,
            )
            p.restore()
        self._paint_lines(p, rect, self.lines, base_opacity, self._scroll)
        p.end()

    def _style_cache_key(self, dpr: float) -> tuple:
        c = self.cfg
        return (
            c.font_family,
            int(c.font_size),
            bool(c.bold),
            bool(c.italic),
            bool(c.uppercase),
            c.text_color,
            c.translation_text_color,
            c.outline_color,
            round(float(c.outline_width), 2),
            c.shadow_color,
            round(float(c.shadow_offset), 2),
            round(float(c.shadow_softness), 2),
            bool(c.overlay_highlight_entities),
            bool(c.overlay_highlight_nouns),
            bool(c.overlay_highlight_keywords),
            c.overlay_highlight_entity_color,
            c.overlay_highlight_keyword_color,
            round(dpr, 2),
        )

    @staticmethod
    def _dim_fill_color(base: QColor) -> QColor:
        """Return a solid, calm muted tint for non-noun connective text (no outline bleed)."""
        lum = 0.2126 * base.redF() + 0.7152 * base.greenF() + 0.0722 * base.blueF()
        out = QColor(base)
        if lum >= 0.40:
            out.setRed(max(0, int(round(base.red() * 0.68))))
            out.setGreen(max(0, int(round(base.green() * 0.68))))
            out.setBlue(max(0, int(round(base.blue() * 0.68))))
        else:
            out.setRed(min(255, int(round(base.red() + (255 - base.red()) * 0.32))))
            out.setGreen(min(255, int(round(base.green() + (255 - base.green()) * 0.32))))
            out.setBlue(min(255, int(round(base.blue() + (255 - base.blue()) * 0.32))))
        return out

    @staticmethod
    def _has_rtl(text: str) -> bool:
        """Detect Hebrew/Arabic/Syriac RTL code points so Qt native Bidi layout is preserved."""
        return any("\u0590" <= ch <= "\u08ff" or "\ufb1d" <= ch <= "\ufdff" or "\ufe70" <= ch <= "\ufeff" for ch in text)

    def _get_line_pixmap(
        self,
        prefix: str,
        body: str,
        sp_hex: str,
        font: QFont,
        fm: QFontMetricsF,
        margin: float,
        dpr: float,
        *,
        is_translation: bool = False,
        spans: tuple[HighlightSpan, ...] = (),
        allow_nouns_dim: bool = True,
    ) -> tuple[QPixmap, float, float]:
        is_rtl = self._has_rtl(body)
        if is_rtl:
            spans = ()
            allow_nouns_dim = False
        span_key = tuple((s.start, s.end, s.kind) for s in spans) if spans else ()
        key = (prefix, body, sp_hex, is_translation, span_key, allow_nouns_dim, self._style_cache_key(dpr))
        cached = self._line_cache.get(key)
        if cached is not None:
            self._line_cache.move_to_end(key)
            return cached

        full = f"{prefix}{body}"
        text_w = fm.horizontalAdvance(full)
        text_h = fm.height()
        pad_x = margin + (max(10.0, float(self.cfg.font_size) * 0.24) if self.cfg.italic else 0.0)
        img_w = max(1, int(math.ceil((text_w + 2.0 * pad_x) * dpr)))
        img_h = max(1, int(math.ceil((text_h + 2.0 * margin) * dpr)))

        img = QImage(img_w, img_h, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        img.setDevicePixelRatio(dpr)

        baseline = margin + fm.ascent()
        nouns_dim = bool(allow_nouns_dim and self.cfg.overlay_highlight_nouns and not is_translation)
        use_spans = bool(body and not is_translation and not is_rtl and (spans or nouns_dim))

        # Build vector glyph paths once so outline, shadow, and fill align with zero scalloping
        has_colored_prefix = bool(prefix and sp_hex)
        prefix_path: QPainterPath | None = None
        body_path: QPainterPath | None = None
        span_paths: dict[str, QPainterPath] | None = None

        if use_spans:
            combined_path = QPainterPath()
            if prefix:
                prefix_path = QPainterPath()
                prefix_path.addText(QPointF(pad_x, baseline), font, prefix)
                combined_path.addPath(prefix_path)
            span_paths = {}
            default_kind = "dim" if nouns_dim else "base"
            cursor = 0
            body_len = len(body)
            runs: list[tuple[int, int, str]] = []
            for sp in spans:
                st = max(cursor, min(body_len, sp.start))
                en = max(st, min(body_len, sp.end))
                if st > cursor:
                    runs.append((cursor, st, default_kind))
                if en > st:
                    runs.append((st, en, sp.kind))
                    cursor = en
            if cursor < body_len:
                runs.append((cursor, body_len, default_kind))
            for st, en, kind in runs:
                seg_txt = body[st:en]
                if not seg_txt:
                    continue
                x_pos = pad_x + fm.horizontalAdvance(f"{prefix}{body[:st]}")
                bucket = span_paths.get(kind)
                if bucket is None:
                    bucket = QPainterPath()
                    span_paths[kind] = bucket
                bucket.addText(QPointF(x_pos, baseline), font, seg_txt)
                combined_path.addText(QPointF(x_pos, baseline), font, seg_txt)
        elif has_colored_prefix:
            prefix_path = QPainterPath()
            prefix_path.addText(QPointF(pad_x, baseline), font, prefix)
            body_path = QPainterPath()
            if body:
                body_path.addText(QPointF(pad_x + fm.horizontalAdvance(prefix), baseline), font, body)
            combined_path = QPainterPath(prefix_path)
            combined_path.addPath(body_path)
        else:
            combined_path = QPainterPath()
            combined_path.addText(QPointF(pad_x, baseline), font, full)

        ow = float(self.cfg.outline_width)
        outline_pen = (
            QPen(
                QColor(self.cfg.outline_color),
                ow * 2.0,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            if ow > 0.0
            else None
        )
        if outline_pen is not None:
            outline_pen.setMiterLimit(2.0)

        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        # Single-pass broadcast-grade vector outline behind crisp vector foreground fill
        if outline_pen is not None:
            p.strokePath(combined_path, outline_pen)

        tr_hex = self.cfg.translation_text_color or "#FFFFD580"
        fill_color = QColor(tr_hex) if is_translation else QColor(self.cfg.text_color)
        if span_paths is not None:
            if prefix_path is not None:
                p.fillPath(prefix_path, QColor(sp_hex) if has_colored_prefix else fill_color)
            kind_colors = {
                "base": fill_color,
                "noun": fill_color,
                "dim": self._dim_fill_color(fill_color),
                "entity": QColor(self.cfg.overlay_highlight_entity_color),
                "keyword": QColor(self.cfg.overlay_highlight_keyword_color),
            }
            for kind, path_obj in span_paths.items():
                p.fillPath(path_obj, kind_colors.get(kind, fill_color))
        elif has_colored_prefix and prefix_path is not None and body_path is not None:
            p.fillPath(prefix_path, QColor(sp_hex))
            if body:
                p.fillPath(body_path, fill_color)
        else:
            p.fillPath(combined_path, fill_color)

        # True separable Gaussian drop shadow composited BEHIND the foreground using its exact alpha silhouette
        shadow = QColor(self.cfg.shadow_color)
        if shadow.alpha() > 0 and (self.cfg.shadow_offset or self.cfg.shadow_softness):
            soft = max(0.0, float(self.cfg.shadow_softness))
            off = float(self.cfg.shadow_offset)
            sigma_px = soft * 0.55 * dpr
            p.save()
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationOver)
            # Extract alpha directly from the already-rasterized foreground (zero duplicate strokePath!)
            bpl = img.bytesPerLine()
            raw = np.frombuffer(img.constBits(), dtype=np.uint8, count=img_h * bpl).reshape(img_h, bpl)
            alpha_full = raw[:, 3 : img_w * 4 : 4]
            if sigma_px > 0.3:
                # Downsample 2x for 4x faster Gaussian blur when sigma >= 1.2 px (visually identical)
                if sigma_px >= 1.2 and img_w >= 8 and img_h >= 8:
                    ds = 2
                    ah = img_h // ds
                    aw = img_w // ds
                    alpha_ds = (
                        alpha_full[: ah * ds, : aw * ds]
                        .reshape(ah, ds, aw, ds)
                        .mean(axis=(1, 3), dtype=np.float32)
                        * (1.0 / 255.0)
                    )
                    blurred = _gaussian_blur_alpha(alpha_ds, sigma_px / ds)
                    sh_h, sh_w = ah, aw
                    draw_w, draw_h = (aw * ds) / dpr, (ah * ds) / dpr
                else:
                    blurred = _gaussian_blur_alpha(alpha_full.astype(np.float32) * (1.0 / 255.0), sigma_px)
                    sh_h, sh_w = img_h, img_w
                    draw_w, draw_h = img_w / dpr, img_h / dpr
                smooth_shadow = True
            else:
                # Crisp hard shadow reusing foreground alpha directly (zero double-composite seam)
                blurred = alpha_full.astype(np.float32) * (1.0 / 255.0)
                sh_h, sh_w = img_h, img_w
                draw_w, draw_h = img_w / dpr, img_h / dpr
                smooth_shadow = False

            scaled_a = np.clip(blurred * shadow.alphaF(), 0.0, 1.0)
            bgra = np.empty((sh_h, sh_w, 4), dtype=np.uint8)
            bgra[:, :, 0] = np.round(scaled_a * shadow.blue()).astype(np.uint8)
            bgra[:, :, 1] = np.round(scaled_a * shadow.green()).astype(np.uint8)
            bgra[:, :, 2] = np.round(scaled_a * shadow.red()).astype(np.uint8)
            bgra[:, :, 3] = np.round(scaled_a * 255.0).astype(np.uint8)
            sh_img = QImage(
                bgra.data,
                sh_w,
                sh_h,
                sh_w * 4,
                QImage.Format.Format_ARGB32_Premultiplied,
            )
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth_shadow)
            p.drawImage(QRectF(off, off, draw_w, draw_h), sh_img)
            p.restore()
        p.end()

        pm = QPixmap.fromImage(img)
        pm.setDevicePixelRatio(dpr)
        res = (pm, text_w, pad_x)
        self._line_cache[key] = res
        while len(self._line_cache) > self._line_cache_max:
            self._line_cache.popitem(last=False)
        return res

    def _paint_lines(
        self,
        p: QPainter,
        rect: QRectF,
        lines: list[DisplayLine],
        opacity: float,
        shift_lines: float,
        *,
        is_live_block: bool = True,
    ) -> None:
        p.save()
        p.setOpacity(opacity)
        font = self._cached_font or _make_font(self.cfg)
        fm = self._cached_fm or QFontMetricsF(font)
        tr_font = getattr(self, "_cached_tr_font", None) or _make_font(self.cfg, scale=0.86)
        tr_fm = getattr(self, "_cached_tr_fm", None) or QFontMetricsF(tr_font)
        step = fm.height() * self.cfg.line_spacing
        margin = _effect_margin(self.cfg)
        dpr = max(1.0, float(self.devicePixelRatioF()))

        left = rect.left() + margin + self.cfg.padding_x
        right = rect.right() - margin - self.cfg.padding_x
        last_baseline = rect.bottom() - margin - self.cfg.padding_y - 6.0 - fm.descent() + shift_lines * step

        draw_items: list[tuple[QPixmap, float, float]] = []
        boxes: list[QRectF] = []

        for i, dl in enumerate(lines):
            prefix = dl.speaker_prefix.upper() if self.cfg.uppercase else dl.speaker_prefix
            body = dl.text.upper() if self.cfg.uppercase else dl.text
            if not (prefix or body):
                continue
            is_tr = bool(dl.is_translation)
            line_font = tr_font if is_tr else font
            line_fm = tr_fm if is_tr else fm
            sp_hex = (
                speaker_color(dl.speaker_id)
                if (prefix and not is_tr and self.cfg.speaker_colors_enabled and dl.speaker_id)
                else ""
            )
            line_spans: tuple[HighlightSpan, ...] = ()
            allow_nouns_dim = True
            if (
                not is_tr
                and dl.text
                and not self._has_rtl(body)
                and (
                    self.cfg.overlay_highlight_entities
                    or self.cfg.overlay_highlight_nouns
                    or self.cfg.overlay_highlight_keywords
                )
            ):
                if len(body) == len(dl.text):
                    line_spans = compute_overlay_highlights(
                        dl.text,
                        entities=bool(self.cfg.overlay_highlight_entities),
                        nouns=bool(self.cfg.overlay_highlight_nouns),
                        keywords=bool(self.cfg.overlay_highlight_keywords),
                        keyword_matcher=self._highlight_kw_matcher,
                        vocab_terms=self._highlight_vocab_terms,
                        skip_trailing_word=(is_live_block and i == len(lines) - 1),
                    )
                else:
                    allow_nouns_dim = False
            pm, w, pad_x = self._get_line_pixmap(
                prefix,
                body,
                sp_hex,
                line_font,
                line_fm,
                margin,
                dpr,
                is_translation=is_tr,
                spans=line_spans,
                allow_nouns_dim=allow_nouns_dim,
            )

            baseline = last_baseline - (len(lines) - 1 - i) * step
            if self.cfg.align == "left":
                x = left
            elif self.cfg.align == "right":
                x = right - w
            else:
                x = (left + right - w) / 2.0

            top = baseline - line_fm.ascent()
            draw_items.append((pm, x - pad_x, top - margin))
            if self.cfg.background in ("line", "block"):
                boxes.append(
                    QRectF(
                        x - self.cfg.padding_x,
                        top - self.cfg.padding_y,
                        w + 2 * self.cfg.padding_x,
                        line_fm.height() + 2 * self.cfg.padding_y,
                    )
                )

        if self.cfg.background in ("line", "block") and boxes:
            bg_path = QPainterPath()
            r = float(self.cfg.corner_radius)
            if self.cfg.background == "block":
                union = boxes[0]
                for b in boxes[1:]:
                    union = union.united(b)
                bg_path.addRoundedRect(union, r, r)
            else:
                for b in boxes:
                    bg_path.addRoundedRect(b, r, r)
                bg_path = bg_path.simplified()
            bg_col = QColor(self.cfg.background_color)
            bg_col.setAlphaF(max(0.0, min(1.0, self.cfg.bg_opacity / 100.0)))
            p.fillPath(bg_path, bg_col)

        # Snap to exact device pixels (including during roll-up) and keep SmoothPixmapTransform off
        # so 6-line translucent UpdateLayeredWindow frames skip costly 7-pixmap bilinear resampling.
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        for pm, dx, dy in draw_items:
            dx = round(dx * dpr) / dpr
            dy = round(dy * dpr) / dpr
            p.drawPixmap(QPointF(dx, dy), pm)
        p.restore()
