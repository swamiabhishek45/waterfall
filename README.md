# Waterfall

An AI model that operates your Linux or Windows desktop in real time. Type or say what you want — "open
Calculator and work out 17% of 2,340", "turn on dark mode", "reply to the last email from Sam" — and watch the
model click, type and scroll for you.

How it works, in one paragraph: each step, Waterfall reads the frontmost window through the accessibility API
(AT-SPI on Linux, UI Automation on Windows) into a numbered list of controls, optionally adds a screenshot, and
streams that to the model. The model answers with one command per line (`click #12`, `type "hello"`,
`key ctrl+l`, `open firefox`, `scroll down`, `set #4 "text"`, `circle #7 "here"`, `say …`, `done`), and each
line runs the moment it arrives, while the model is still writing. You can type a new instruction mid-task to
steer it, press Stop (or Esc twice) to stop it, and simply grab the mouse to take over: it pauses until you let
go.

## Safety

- Anything that sends, deletes, buys, posts or quits asks you first (Allow / Deny on the command bar), unless
  your instruction already said to do exactly that.
- Typing into password fields, dangerous shell commands, Ctrl+Q / Alt+F4 / lock / log out, and moving files to
  the Trash are gated the same way.
- API keys live in the system keyring (Secret Service on Linux, Credential Manager on Windows) and are never
  logged.
- What the model sees (window text and, for vision models, screenshots) goes to the provider you pick. Pick a
  local model (Ollama, LM Studio) to keep everything on your machine.

## Install

Python 3.10+.

### Linux (GNOME on Wayland or X11; other X11 desktops work too)

```bash
sudo apt install python3-gi gir1.2-atspi-2.0 gstreamer1.0-pipewire gstreamer1.0-plugins-good wl-clipboard
python3 -m venv --system-site-packages .venv      # system site packages: PyGObject comes from apt
.venv/bin/pip install -e .                        # add [voice] for speech input
.venv/bin/waterfall setup                         # asks before each step
.venv/bin/waterfall                               # or press Ctrl+Alt+Space once setup has added the shortcut
```

`waterfall setup` offers to:

1. turn on accessibility (`org.gnome.desktop.interface toolkit-accessibility`),
2. install the **Waterfall Helper** GNOME Shell extension — it tells Waterfall which window is in front and
   where it is, which Wayland does not let ordinary apps know. **Log out and back in once** to load it. Without
   it Waterfall still works, but window positions are estimated (maximized windows are exact),
3. bind **Ctrl+Alt+Space** to show/hide the command bar, and add an app-menu launcher,
4. make Chrome, Chromium, Edge, Brave, VS Code, Slack, Discord and other Chromium/Electron apps expose their
   controls (`--force-renderer-accessibility`). **Restart those apps** afterwards. Waterfall's own `open`
   command already launches them this way.

On Wayland, mouse, keyboard and screenshots go through GNOME's Remote Desktop portal (Mutter): GNOME may show a
"remote control" indicator while Waterfall works. On X11 they go through XTest.

### Windows 10 / 11

```powershell
py -m venv .venv
.venv\Scripts\pip install -e .
.venv\Scripts\waterfall
```

Windows apps expose UI Automation out of the box (Chrome and Edge included). Windows will not let any program
type into windows of apps running as administrator unless Waterfall also runs as administrator. Bind a hotkey
by giving the Start-menu shortcut a "Shortcut key", or run `waterfall toggle` from your own launcher.

## Models

Pick one in Settings (tray icon → Settings, or the model menu on the command bar).

| Provider | Key | Notes |
|---|---|---|
| Claude Code | your Claude subscription | uses the `claude` CLI if installed and signed in; Haiku / Sonnet / Opus |
| OpenCode | none | free models through the `opencode` CLI |
| OpenAI | API key | Streams text and screenshot-based desktop guidance through the Responses API |
| Anthropic, Gemini, Groq, OpenRouter, DeepSeek, Kimi, MiniMax | API key | |
| Ollama, LM Studio | none | local; nothing leaves your machine |
| Any Anthropic- or OpenAI-compatible API | optional | set the base URL |

Models that cannot read images get the element list only; "Screenshots" in Settings controls when images are
sent.

### OpenAI and Skydive

[Skydive](https://openai.com/index/meet-skydive/) runs in the ChatGPT desktop app for Mac and Windows.
Waterfall provides a similar voice-and-text workflow on Linux and Windows using OpenAI's public API.
It sends accessibility text and optional screenshots to the selected model, then runs commands through
Waterfall's own desktop controls and confirmation prompts.

In Waterfall Settings, select **OpenAI**, add a [platform API key](https://platform.openai.com/api-keys),
and choose **gpt-6.1-terra** for visual desktop tasks or **gpt-6.3-astra** for more complex tasks.
Use **Test connection** to check model access. For launches from a terminal,
`WATERFALL_OPENAI_API_KEY` overrides the saved OpenAI key. `OPENAI_API_KEY` is a fallback when no key
is saved. If you keep `WATERFALL_OPENAI_API_KEY` in the project's `.env` file, launch with
`(set -a; . ./.env; .venv/bin/waterfall)`. OpenAI API billing applies.

## Command line

```
waterfall                     start the app (tray icon + command bar)
waterfall toggle | show | stop | settings | quit | voice
waterfall submit "…"          send an instruction to the running app
waterfall run "…" [--yes]     run one task in this terminal, without the command bar
waterfall dry-run "…"         let the model plan against the real screen; nothing is clicked or typed
waterfall dump-screen         print what the model would see (add --screenshot FILE)
waterfall doctor              check accessibility, input, screenshots, providers
waterfall list-models
waterfall setup               Linux desktop integration (asks before each change)
```

Logs: `~/.local/share/waterfall/waterfall.log` (Linux), `%LOCALAPPDATA%\waterfall\waterfall.log` (Windows).

## Real-time control

Waterfall reads native accessibility controls and optionally a display screenshot. While the model
works on a screenshot, a separate local preview keeps just the newest sample. Sampling slows from
150 ms to 1.2 s between reads when the image is unchanged and stops during review, pause and idle.
These extra frames stay in memory on the desktop. Model requests still use the configured backend's
normal streaming connection. The Responses adapter removes earlier images and compacts older control lists.

Each observation has a frame number and a timestamp. The ordered input worker checks the source frame,
window identity and geometry before clicking. With an image it also checks for substantial visual changes
near the target. A failed check drops the remaining batch and reports the failure so the agent can look
again. Animation can trigger a retry, and small changes or a switch just after validation can escape detection.
Cursor speed is independent of model speed. Task active time in the log excludes pauses and approval waits.

For sensitive work, enable **Restrict tasks to the first window** in Settings before starting a task.
This starts a fresh conversation for each task, disables screenshots, app launches and instant commands,
and checks live focus before input. It needs a stable native window ID (on GNOME Wayland, use the helper).
It cannot sandbox an application or prevent its own shortcuts, links or scripts from affecting other apps.
Keep reviewing sensitive actions. Press **Esc** twice with the command bar focused to stop a task.

## Voice

On GNOME, **Ctrl+Alt+Space** opens Waterfall and starts listening when hands-free mode is enabled.
Press the same shortcut again, or click **×**, to quit and release the microphone. In hands-free mode,
say “open Calculator”, “scroll down”, “page up”, “zoom in”, “next tab”, “new tab”, or “stop” to act
as words arrive. App launches use an exact match against installed apps. The microphone also supports
these commands in single-command mode. Spoken instructions stay out of the text field and chat history.
Other instructions submit after a short pause. You can still say “go now” to submit one before the pause.
The application log reports connection, transcription, screen observation and model response timings.

Click the microphone on the command bar, or press **Ctrl+Alt+V** (added by `waterfall setup`; the command is
`waterfall voice`), and say what you want. A short pause sends it; Waterfall then does it. Turn on "Speak
replies" in Settings to hear its answers.

In **Auto** hands-free mode with a local Vosk model, instant commands enabled and no wake word,
Waterfall tries recognized shortcuts and unique installed app names locally first. Other speech can
go to OpenAI with the buffered beginning of the request. Local recognition can delay that fallback by
up to roughly 2.5 seconds. If the microphone queue overflows, Waterfall skips the interrupted phrase
until the next pause. Repeat the command after a pause if this happens.

Settings → Voice picks the engine:

- **OpenAI realtime** (chosen automatically when an OpenAI API key is set): your speech is streamed to OpenAI's
  Realtime transcription, starting with `gpt-live-transcribe`, while listening. Hands-free mode reuses
  the transcription connection between commands. Replies are read with OpenAI's
  `gpt-4o-mini-tts`. Billed per minute of audio by OpenAI. Needs `pip install -e .[voice]`.
- **Offline (Vosk)** keeps speech recognition local. The selected task model may still receive text and screens. `pip install -e .[voice]`, then unzip a
  [Vosk model](https://alphacephei.com/vosk/models) (e.g. `vosk-model-small-en-us-0.15`, 40 MB) into
  `~/.local/share/waterfall/vosk-model/` or choose its folder in Settings. Replies use `spd-say` / `espeak-ng`
  (Linux) or the built-in Windows voice.

On Linux the microphone is read with `pw-record` (PipeWire) or `arecord`, and replies are played with `pw-play`
/ `aplay`; on Windows with sounddevice and the built-in player.

## Layout

```
waterfall/
  core/          platform-independent: action language, streaming parser, agent loop, prompt, risk checks,
                 instant commands, app/URL resolution, accessibility-tree labeling
  models/        model sessions: Anthropic / OpenAI / Ollama HTTP, Claude Code CLI, OpenCode
  platform/      Desktop interface; linux/ (AT-SPI worker, Mutter, X11, GNOME extension), windows/ (UIA worker,
                 SendInput, Win32)
  perception.py  builds the observation (element list + screenshot) for the model
  executor.py    runs actions: targeting, focus and typing checks, approvals, drawings
  app.py, ui/    Qt app: command bar, overlay (agent cursor, ripples, drawings), settings, tray
tests/           pytest
```

## Development

```bash
.venv/bin/pip install -e .[dev]
.venv/bin/pytest
.venv/bin/pyflakes waterfall tests
```

## License

MIT.
