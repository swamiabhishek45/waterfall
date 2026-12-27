"""The Settings window. Changes are saved as you make them."""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from .. import APP_NAME
from ..models.config import BACKEND_OPENCODE, preset_by_id
from ..settings import (CLAUDE_MODELS, CLAUDE_PROVIDER_ID, IMAGE_MODES, MOUSE_SPEEDS, SCREENSHOT_POLICIES, VOICE_ENGINES,
                        SCREENSHOT_WIDTHS, AppSettings, KeyStore, api_model, provider_choices)


class SettingsWindow(QDialog):
    """`run_async(coro_factory, on_done)` runs a coroutine on the agent loop and calls `on_done(result,
    error)` back on the Qt thread."""

    changed = Signal()

    def __init__(self, settings: AppSettings, keys: KeyStore, run_async: Callable, status: Callable[[], str]):
        super().__init__(None)
        self.settings = settings
        self.keys = keys
        self.run_async = run_async
        self.status_fn = status
        self.setWindowTitle(f"{APP_NAME} Settings")
        self.resize(560, 720)
        self._loading = False
        self._key_timer = QTimer(self)
        self._key_timer.setSingleShot(True)
        self._key_timer.timeout.connect(self._save_key)

        root = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        scroll.setWidget(inner)
        root.addWidget(scroll)

        # Model
        box = QGroupBox("Model")
        form = QFormLayout(box)
        self.provider = QComboBox()
        self.provider.addItem("Claude Code (your Claude subscription)", CLAUDE_PROVIDER_ID)
        for p in provider_choices():
            self.provider.addItem(p.title, p.id)
        self.provider.currentIndexChanged.connect(self._provider_changed)
        form.addRow("Provider", self.provider)
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.setInsertPolicy(QComboBox.NoInsert)
        self.model.activated.connect(self._model_changed)
        self.model.lineEdit().editingFinished.connect(self._model_changed)
        self.list_button = QPushButton("List models")
        self.list_button.clicked.connect(self._list_models)
        row = QHBoxLayout()
        row.addWidget(self.model, 1)
        row.addWidget(self.list_button)
        form.addRow("Model", row)
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.Password)
        self.key.setPlaceholderText("Paste your API key")
        self.key.textEdited.connect(lambda _: self._key_timer.start(500))
        self.key_help = QPushButton("Get a key")
        self.key_help.clicked.connect(self._open_key_help)
        row = QHBoxLayout()
        row.addWidget(self.key, 1)
        row.addWidget(self.key_help)
        self.key_row_label = QLabel("API key")
        form.addRow(self.key_row_label, row)
        self.base_url = QLineEdit()
        self.base_url.setPlaceholderText("https://…")
        self.base_url.editingFinished.connect(self._base_url_changed)
        self.base_url_label = QLabel("Base URL")
        form.addRow(self.base_url_label, self.base_url)
        self.image_mode = QComboBox()
        for k, v in IMAGE_MODES.items():
            self.image_mode.addItem(v, k)
        self.image_mode.currentIndexChanged.connect(self._image_mode_changed)
        self.image_label = QLabel("Images to model")
        form.addRow(self.image_label, self.image_mode)
        self.effort = QComboBox()
        for e in ("low", "medium", "high"):
            self.effort.addItem(e.capitalize(), e)
        self.effort.currentIndexChanged.connect(lambda _: self._set(effort=self.effort.currentData()))
        self.effort_label = QLabel("Effort")
        form.addRow(self.effort_label, self.effort)
        self.claude_path = QLineEdit()
        self.claude_path.setPlaceholderText("found automatically")
        self.claude_path.editingFinished.connect(lambda: self._set(claude_path=self.claude_path.text().strip()))
        self.claude_path_label = QLabel("claude path")
        form.addRow(self.claude_path_label, self.claude_path)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: palette(mid);")
        form.addRow(self.note)
        self.test_button = QPushButton("Test connection")
        self.test_button.clicked.connect(self._test)
        self.test_result = QLabel()
        self.test_result.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.test_button)
        row.addWidget(self.test_result, 1)
        form.addRow(row)
        lay.addWidget(box)

        # Behavior
        box = QGroupBox("Behavior")
        form = QFormLayout(box)
        self.mouse_speed = QComboBox()
        for m in MOUSE_SPEEDS:
            self.mouse_speed.addItem(m.capitalize(), m)
        self.mouse_speed.currentIndexChanged.connect(lambda _: self._set(mouse_speed=self.mouse_speed.currentData()))
        form.addRow("Pointer speed", self.mouse_speed)
        self.shots = QComboBox()
        for k, v in SCREENSHOT_POLICIES.items():
            self.shots.addItem(v, k)
        self.shots.currentIndexChanged.connect(lambda _: self._set(screenshot_policy=self.shots.currentData()))
        form.addRow("Screenshots", self.shots)
        self.shot_width = QComboBox()
        for w in SCREENSHOT_WIDTHS:
            self.shot_width.addItem(f"{w} px", w)
        self.shot_width.currentIndexChanged.connect(lambda _: self._set(screenshot_width=self.shot_width.currentData()))
        form.addRow("Screenshot width", self.shot_width)
        self.max_steps = QSpinBox()
        self.max_steps.setRange(5, 200)
        self.max_steps.valueChanged.connect(lambda v: self._set(max_steps_per_task=int(v)))
        form.addRow("Max steps per task", self.max_steps)
        self.pause_input = QCheckBox("Pause when I use the mouse or keyboard")
        self.pause_input.toggled.connect(lambda v: self._set(pause_on_user_input=bool(v)))
        form.addRow(self.pause_input)
        self.restrict = QCheckBox("Restrict tasks to the first window (no screenshots or instant commands)")
        self.restrict.toggled.connect(lambda v: self._set(restrict_window=bool(v)))
        form.addRow(self.restrict)
        self.keep_ann = QCheckBox("Keep drawings on screen after a task")
        self.keep_ann.toggled.connect(lambda v: self._set(keep_annotations=bool(v)))
        form.addRow(self.keep_ann)
        self.instant = QCheckBox("Run simple commands instantly (open X, scroll down, new tab…)")
        self.instant.toggled.connect(lambda v: self._set(instant_commands=bool(v)))
        form.addRow(self.instant)
        self.speak = QCheckBox("Speak replies aloud")
        self.speak.toggled.connect(lambda v: self._set(speak_replies=bool(v)))
        form.addRow(self.speak)
        self.voice_engine = QComboBox()
        for k, v in VOICE_ENGINES.items():
            self.voice_engine.addItem(v, k)
        self.voice_engine.currentIndexChanged.connect(lambda _: self._set(voice_engine=self.voice_engine.currentData()))
        form.addRow("Voice", self.voice_engine)
        self.quiet = QCheckBox("Quiet: just do it — no spoken or written replies")
        self.quiet.toggled.connect(lambda v: self._set(quiet=bool(v)))
        form.addRow("", self.quiet)
        self.handsfree = QCheckBox("Listen all the time (hands-free): every sentence I say is an instruction")
        self.handsfree.toggled.connect(lambda v: self._set(voice_handsfree=bool(v)))
        form.addRow("", self.handsfree)
        self.wake_word = QLineEdit()
        self.wake_word.setPlaceholderText("optional, e.g. Waterfall — then only \"Waterfall, …\" sentences count")
        self.wake_word.editingFinished.connect(lambda: self._set(voice_wake_word=self.wake_word.text().strip()))
        form.addRow("Wake word", self.wake_word)
        self.voice_model = QLineEdit()
        self.voice_model.setPlaceholderText("path to a Vosk model folder (optional)")
        self.voice_model.editingFinished.connect(lambda: self._set(voice_model_path=self.voice_model.text().strip()))
        form.addRow("Voice model", self.voice_model)
        self.anchor = QComboBox()
        for k, v in (("leading", "Left"), ("center", "Center"), ("trailing", "Right")):
            self.anchor.addItem(v, k)
        self.anchor.currentIndexChanged.connect(lambda _: self._set(bar_anchor=self.anchor.currentData()))
        form.addRow("Command bar position", self.anchor)
        lay.addWidget(box)

        box = QGroupBox("Custom instructions")
        v = QVBoxLayout(box)
        self.custom = QPlainTextEdit()
        self.custom.setPlaceholderText("Anything Waterfall should always know or do (added to its instructions).")
        self.custom.setFixedHeight(90)
        v.addWidget(self.custom)
        self._custom_timer = QTimer(self)
        self._custom_timer.setSingleShot(True)
        self._custom_timer.timeout.connect(lambda: self._set(custom_instructions=self.custom.toPlainText().strip()))
        self.custom.textChanged.connect(lambda: self._custom_timer.start(800))
        lay.addWidget(box)

        box = QGroupBox("Status")
        v = QVBoxLayout(box)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.status)
        refresh = QPushButton("Check again")
        refresh.clicked.connect(self._refresh_status)
        v.addWidget(refresh, 0, Qt.AlignLeft)
        lay.addWidget(box)
        lay.addStretch(1)

        bottom = QHBoxLayout()
        bottom.addWidget(QLabel("Changes are saved as you make them."))
        bottom.addStretch(1)
        done = QPushButton("Done")
        done.clicked.connect(self.close)
        bottom.addWidget(done)
        root.addLayout(bottom)
        self.load()

    # MARK: Loading

    def load(self):
        self._loading = True
        s = self.settings
        self.provider.setCurrentIndex(max(0, self.provider.findData(s.provider_id)))
        self._fill_provider()
        self.mouse_speed.setCurrentIndex(max(0, self.mouse_speed.findData(s.mouse_speed)))
        self.shots.setCurrentIndex(max(0, self.shots.findData(s.screenshot_policy)))
        self.shot_width.setCurrentIndex(max(0, self.shot_width.findData(s.screenshot_width)))
        self.max_steps.setValue(s.max_steps_per_task)
        self.pause_input.setChecked(s.pause_on_user_input)
        self.restrict.setChecked(s.restrict_window)
        self.keep_ann.setChecked(s.keep_annotations)
        self.instant.setChecked(s.instant_commands)
        self.speak.setChecked(s.speak_replies)
        self.voice_model.setText(s.voice_model_path)
        self.voice_engine.setCurrentIndex(max(0, self.voice_engine.findData(s.voice_engine)))
        self.quiet.setChecked(s.quiet)
        self.handsfree.setChecked(s.voice_handsfree)
        self.wake_word.setText(s.voice_wake_word)
        self.anchor.setCurrentIndex(max(0, self.anchor.findData(s.bar_anchor)))
        if self.custom.toPlainText().strip() != s.custom_instructions:
            self.custom.setPlainText(s.custom_instructions)
        self.claude_path.setText(s.claude_path)
        self._loading = False
        self._refresh_status()

    def _fill_provider(self):
        s = self.settings
        pid = self.provider.currentData()
        claude = pid == CLAUDE_PROVIDER_ID
        p = None if claude else preset_by_id(pid)
        self.model.clear()
        if claude:
            for mid, name, detail in CLAUDE_MODELS:
                self.model.addItem(f"{name} — {detail}", mid)
            idx = self.model.findData(s.model)
            self.model.setCurrentIndex(max(0, idx))
            self.model.setEditable(False)
        else:
            self.model.setEditable(True)
            current = api_model(s.model) if s.provider_id == pid else s.provider_models.get(pid, p.default_model)
            names = list(p.models)
            if current and current not in names:
                names.append(current)
            for n in names:
                self.model.addItem(n, n)
            self.model.setCurrentIndex(max(0, self.model.findData(current)))
            if not names:
                self.model.setEditText(current or "")
        is_oc = p is not None and p.backend == BACKEND_OPENCODE
        needs_key = p is not None and not is_oc and (p.needs_api_key or p.allows_custom_base_url)
        for w in (self.key, self.key_help, self.key_row_label):
            w.setVisible(needs_key)
        self.key_help.setVisible(needs_key and bool(p and p.key_help_url))
        if p is not None and needs_key:
            self.key.setText(self.keys.get(p.id))
        show_url = p is not None and p.allows_custom_base_url
        self.base_url.setVisible(show_url)
        self.base_url_label.setVisible(show_url)
        if show_url:
            self.base_url.setText(s.provider_base_urls.get(p.id, ""))
            self.base_url.setPlaceholderText(p.base_url)
        for w in (self.image_mode, self.image_label):
            w.setVisible(p is not None)
        if p is not None:
            self.image_mode.setCurrentIndex(max(0, self.image_mode.findData(s.image_mode(p))))
        for w in (self.effort, self.effort_label, self.claude_path, self.claude_path_label):
            w.setVisible(claude)
        self.effort.setCurrentIndex(max(0, self.effort.findData(s.effort)))
        self.list_button.setVisible(not claude)
        from ..models.config import CLAUDE_CODE
        self.note.setText((CLAUDE_CODE if claude else p).setup_note)
        self.test_result.setText("")

    # MARK: Changes

    def _set(self, **changes):
        if self._loading:
            return
        self.settings.update(**changes)
        self.changed.emit()

    def _provider_changed(self, _):
        if self._loading:
            return
        pid = self.provider.currentData()
        self.settings.select_provider(pid)
        self._loading = True
        self._fill_provider()
        self._loading = False
        self.changed.emit()
        self._refresh_status()

    def _model_changed(self, *_):
        if self._loading:
            return
        pid = self.provider.currentData()
        if pid == CLAUDE_PROVIDER_ID:
            mid = self.model.currentData()
        else:
            text = self.model.currentText().strip()
            mid = f"{pid}/{text}"
        if mid and mid != self.settings.model:
            self._set(model=mid)

    def _save_key(self):
        pid = self.provider.currentData()
        if pid and pid != CLAUDE_PROVIDER_ID:
            self.keys.set(pid, self.key.text())
            self.changed.emit()

    def _base_url_changed(self):
        pid = self.provider.currentData()
        urls = dict(self.settings.provider_base_urls)
        t = self.base_url.text().strip()
        if t:
            urls[pid] = t
        else:
            urls.pop(pid, None)
        self._set(provider_base_urls=urls)

    def _image_mode_changed(self, _):
        pid = self.provider.currentData()
        if pid == CLAUDE_PROVIDER_ID:
            return
        modes = dict(self.settings.provider_image_modes)
        m = self.image_mode.currentData()
        if m == "automatic":
            modes.pop(pid, None)
        else:
            modes[pid] = m
        self._set(provider_image_modes=modes)

    def _open_key_help(self):
        p = preset_by_id(self.provider.currentData())
        if p and p.key_help_url:
            QDesktopServices.openUrl(QUrl(p.key_help_url))

    # MARK: Async checks

    def _test(self):
        self._key_timer.stop()
        self._save_key()
        self._model_changed()
        self.test_result.setText("Testing…")
        self.test_button.setEnabled(False)

        def done(result, error):
            self.test_button.setEnabled(True)
            if error is not None:
                self.test_result.setText(f"✗ {error}")
            else:
                ok, message = result
                self.test_result.setText(("✓ " if ok else "✗ ") + message)

        self.run_async("test", done)

    def _list_models(self):
        self._save_key()
        self.list_button.setEnabled(False)

        def done(result, error):
            self.list_button.setEnabled(True)
            if error is not None or not result:
                self.test_result.setText(f"✗ {error or 'no models listed'}")
                return
            current = self.model.currentText()
            self._loading = True
            self.model.clear()
            for n in result:
                self.model.addItem(n, n)
            i = self.model.findData(current)
            if i >= 0:
                self.model.setCurrentIndex(i)
            else:
                self.model.setEditText(current)
            self._loading = False
            self.test_result.setText(f"{len(result)} models")

        self.run_async("list_models", done)

    def _refresh_status(self):
        try:
            self.status.setText(self.status_fn())
        except Exception as e:  # noqa: BLE001
            self.status.setText(str(e))

    def show_window(self):
        self.load()
        self.show()
        self.raise_()
        self.activateWindow()

