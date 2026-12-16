"""A transparent, click-through window over the whole screen: the agent's cursor badge gliding to its
targets, a ripple where it clicks, and the model's drawings (circle, box, highlight, arrow, note, path)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QGuiApplication, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

ACCENT = QColor("#38bdf8")
STROKE = 3.0
LABEL_MAX_WIDTH = 260
NOTE_MAX_WIDTH = 320
DRAW_ON_SECONDS = 0.35
RIPPLE_SECONDS = 0.45
CURSOR_IDLE_FADE = 2.5


@dataclass
class _Ripple:
    x: float
    y: float
    started: float


@dataclass
class _Drawing:
    kind: str
    rect: Optional[QRectF]
    points: List[QPointF]
    label: Optional[str]
    color: QColor
    started: float


class Overlay(QWidget):
    def __init__(self):
        flags = (Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool | Qt.WindowTransparentForInput
                 | Qt.X11BypassWindowManagerHint | Qt.WindowDoesNotAcceptFocus)
        super().__init__(None, flags)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setWindowTitle("Waterfall overlay")
        self._origin = QPointF(0, 0)
        self._cursor_from: Optional[QPointF] = None
        self._cursor_to: Optional[QPointF] = None
        self._cursor_start = 0.0
        self._cursor_duration = 0.0
        self._cursor_last = 0.0
        self._ripples: List[_Ripple] = []
        self._drawings: List[_Drawing] = []
        self.agent_active = False
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(16)
        self._fit_screen()

    def _fit_screen(self):
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        g = screen.geometry()
        self.setGeometry(g)
        self._origin = QPointF(g.x(), g.y())

    # MARK: API (Qt thread; points in global screen coordinates)

    def move_agent_cursor(self, x: float, y: float, duration: float) -> None:
        self._ensure_visible()
        now = time.monotonic()
        current = self._cursor_position(now)
        self._cursor_from = current if current is not None else QPointF(x, y)
        self._cursor_to = QPointF(x, y)
        self._cursor_start = now
        self._cursor_duration = max(0.0, duration)
        self._cursor_last = now

    def show_click_ripple(self, x: float, y: float) -> None:
        self._ensure_visible()
        self._ripples.append(_Ripple(x, y, time.monotonic()))
        self._cursor_last = time.monotonic()

    def show_annotation(self, kind: str, rect: Optional[Tuple[float, float, float, float]],
                        points: List[Tuple[float, float]], label: Optional[str], color: Optional[str]) -> None:
        self._ensure_visible()
        r = QRectF(*rect) if rect else None
        c = QColor(color) if color else QColor(ACCENT)
        self._drawings.append(_Drawing(kind, r, [QPointF(px, py) for px, py in points], label, c, time.monotonic()))
        del self._drawings[:-30]

    def clear_annotations(self) -> None:
        self._drawings.clear()
        self.update()

    def task_ended(self, keep_annotations: bool) -> None:
        self.agent_active = False
        if not keep_annotations:
            self._drawings.clear()
        self.update()

    def _ensure_visible(self):
        if not self.isVisible():
            self._fit_screen()
            self.show()
            self.raise_()

    # MARK: Animation

    def _cursor_position(self, now: float) -> Optional[QPointF]:
        if self._cursor_to is None:
            return None
        if self._cursor_duration <= 0 or self._cursor_from is None:
            return self._cursor_to
        t = min(1.0, (now - self._cursor_start) / self._cursor_duration)
        e = 1 - (1 - t) ** 3
        return QPointF(self._cursor_from.x() + (self._cursor_to.x() - self._cursor_from.x()) * e,
                       self._cursor_from.y() + (self._cursor_to.y() - self._cursor_from.y()) * e)

    def _tick(self):
        now = time.monotonic()
        self._ripples = [r for r in self._ripples if now - r.started < RIPPLE_SECONDS]
        cursor_visible = self._cursor_to is not None and (self.agent_active or now - self._cursor_last < CURSOR_IDLE_FADE)
        if not cursor_visible and not self.agent_active:
            self._cursor_to = None
        if not self._ripples and not self._drawings and self._cursor_to is None:
            if self.isVisible():
                self.hide()
            return
        self.update()

    # MARK: Painting

    def _local(self, p: QPointF) -> QPointF:
        return QPointF(p.x() - self._origin.x(), p.y() - self._origin.y())

    def _local_rect(self, r: QRectF) -> QRectF:
        return QRectF(r.x() - self._origin.x(), r.y() - self._origin.y(), r.width(), r.height())

    def paintEvent(self, _):
        now = time.monotonic()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        for d in self._drawings:
            self._paint_drawing(p, d, now)
        for r in self._ripples:
            t = (now - r.started) / RIPPLE_SECONDS
            radius = 8 + 26 * t
            c = QColor(ACCENT)
            c.setAlphaF(max(0.0, 0.8 * (1 - t)))
            p.setPen(QPen(c, 3))
            p.setBrush(Qt.NoBrush)
            center = self._local(QPointF(r.x, r.y))
            p.drawEllipse(center, radius, radius)
        pos = self._cursor_position(now)
        if pos is not None:
            alpha = 1.0
            if not self.agent_active:
                alpha = max(0.0, 1 - (now - self._cursor_last) / CURSOR_IDLE_FADE)
            self._paint_cursor(p, self._local(pos), alpha)
        p.end()

    def _paint_cursor(self, p: QPainter, at: QPointF, alpha: float):
        x, y = at.x(), at.y()
        arrow = QPolygonF([QPointF(x, y), QPointF(x + 4, y + 17), QPointF(x + 8.5, y + 12.5), QPointF(x + 16, y + 14)])
        fill = QColor(ACCENT)
        fill.setAlphaF(0.95 * alpha)
        outline = QColor(255, 255, 255)
        outline.setAlphaF(alpha)
        p.setPen(QPen(outline, 1.6))
        p.setBrush(fill)
        p.drawPolygon(arrow)
        badge = QRectF(x + 14, y + 14, 12, 12)
        p.setBrush(fill)
        p.setPen(Qt.NoPen)
        p.drawEllipse(badge)

    def _pen(self, color: QColor, width: float, alpha: float = 1.0) -> QPen:
        c = QColor(color)
        c.setAlphaF(alpha)
        pen = QPen(c, width)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        return pen

    def _paint_drawing(self, p: QPainter, d: _Drawing, now: float):
        progress = min(1.0, (now - d.started) / DRAW_ON_SECONDS)
        anchor = d.rect or (QRectF(d.points[0].x() - 20, d.points[0].y() - 20, 40, 40) if d.points else None)
        label = (d.label or "").strip() or None
        halo = QColor(0, 0, 0, 50)
        if d.kind == "circle" and anchor is not None:
            oval = self._local_rect(anchor.adjusted(-8, -8, 8, 8))
            path = QPainterPath()
            path.arcMoveTo(oval, 90)
            path.arcTo(oval, 90, -360 * progress)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(halo, STROKE + 3))
            p.drawPath(path)
            p.setPen(self._pen(d.color, STROKE))
            p.drawPath(path)
            if label:
                self._pill(p, label, oval, d.color)
        elif d.kind == "box" and anchor is not None:
            box = self._local_rect(anchor.adjusted(-4, -4, 4, 4))
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(halo, 5))
            p.drawRoundedRect(box, 6, 6)
            p.setPen(self._pen(d.color, 2.5))
            p.drawRoundedRect(box, 6, 6)
            if label:
                self._pill(p, label, box, d.color)
        elif d.kind == "highlight" and anchor is not None:
            area = self._local_rect(anchor.adjusted(-3, -3, 3, 3))
            fill = QColor(d.color)
            fill.setAlphaF(0.18)
            p.setBrush(fill)
            p.setPen(self._pen(d.color, 1.5))
            p.drawRoundedRect(area, 5, 5)
            if label:
                self._pill(p, label, area, d.color)
        elif d.kind == "arrow" and anchor is not None:
            target = self._local_rect(anchor)
            screen = self.rect()
            # Come in from the side with more room, ending just outside the target.
            from_left = target.center().x() > screen.width() / 2
            tip = QPointF(target.left() - 6 if from_left else target.right() + 6, target.center().y())
            tail = QPointF(tip.x() + (-120 if from_left else 120), tip.y() - 70)
            cur = QPointF(tail.x() + (tip.x() - tail.x()) * progress, tail.y() + (tip.y() - tail.y()) * progress)
            p.setPen(QPen(halo, STROKE + 3))
            p.drawLine(tail, cur)
            p.setPen(self._pen(d.color, STROKE))
            p.drawLine(tail, cur)
            if progress >= 1:
                ang = math.atan2(tip.y() - tail.y(), tip.x() - tail.x())
                head = QPolygonF([tip, QPointF(tip.x() - 14 * math.cos(ang - 0.45), tip.y() - 14 * math.sin(ang - 0.45)),
                                  QPointF(tip.x() - 14 * math.cos(ang + 0.45), tip.y() - 14 * math.sin(ang + 0.45))])
                p.setBrush(d.color)
                p.setPen(Qt.NoPen)
                p.drawPolygon(head)
            if label:
                self._pill(p, label, QRectF(tail.x() - 1, tail.y() - 1, 2, 2), d.color, above=True)
        elif d.kind == "note" and label:
            self._bubble(p, label, self._local_rect(d.rect) if d.rect else None)
        elif d.kind == "path":
            pts = [self._local(q) for q in d.points]
            if len(pts) >= 2:
                path = QPainterPath(pts[0])
                n = max(1, int((len(pts) - 1) * progress + 0.999))
                for q in pts[1:n + 1]:
                    path.lineTo(q)
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(halo, STROKE + 3))
                p.drawPath(path)
                p.setPen(self._pen(d.color, STROKE))
                p.drawPath(path)
                if label:
                    last = pts[-1]
                    self._pill(p, label, QRectF(last.x() + 10, last.y() + 8, 1, 1), d.color)
            elif anchor is not None:
                p.setPen(self._pen(d.color, STROKE))
                p.drawEllipse(self._local_rect(anchor.adjusted(-4, -4, 4, 4)))

    def _pill(self, p: QPainter, text: str, near: QRectF, color: QColor, above: bool = False):
        font = QFont()
        font.setPointSizeF(10)
        font.setWeight(QFont.DemiBold)
        fm = QFontMetricsF(font)
        text = fm.elidedText(text.replace("\n", " "), Qt.ElideRight, LABEL_MAX_WIDTH)
        w = fm.horizontalAdvance(text) + 16
        h = fm.height() + 8
        x = near.center().x() - w / 2
        y = near.top() - h - 6 if above else near.bottom() + 6
        if y + h > self.height() - 8:
            y = near.top() - h - 6
        if y < 8:
            y = near.bottom() + 6
        x = max(8.0, min(x, self.width() - w - 8))
        r = QRectF(x, y, w, h)
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawRoundedRect(r, h / 2, h / 2)
        p.setFont(font)
        p.setPen(QColor("white") if color.lightnessF() < 0.7 else QColor("black"))
        p.drawText(r, Qt.AlignCenter, text)

    def _bubble(self, p: QPainter, text: str, near: Optional[QRectF]):
        font = QFont()
        font.setPointSizeF(11)
        fm = QFontMetricsF(font)
        bound = fm.boundingRect(QRectF(0, 0, NOTE_MAX_WIDTH, 2000), Qt.TextWordWrap, text)
        w, h = bound.width() + 24, bound.height() + 18
        if near is not None:
            x, y = near.right() + 12, near.top()
            if x + w > self.width() - 8:
                x = near.left() - w - 12
        else:
            x, y = self.width() - w - 24, 80
        x = max(8.0, min(x, self.width() - w - 8))
        y = max(8.0, min(y, self.height() - h - 8))
        r = QRectF(x, y, w, h)
        p.setPen(QPen(QColor(255, 255, 255, 40), 1))
        p.setBrush(QColor(24, 24, 27, 235))
        p.drawRoundedRect(r, 10, 10)
        p.setFont(font)
        p.setPen(QColor("#f4f4f5"))
        p.drawText(r.adjusted(12, 9, -12, -9), Qt.TextWordWrap, text)
