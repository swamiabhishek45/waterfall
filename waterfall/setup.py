"""`waterfall setup`: the one-time changes that let Waterfall work well on a Linux desktop. Each change is
explained and asked for (unless --yes); all of them can be undone."""
from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
from typing import List, Optional

from . import APP_NAME

EXT_UUID = "waterfall-helper@waterfall.local"
KEYBINDING_PATH = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/waterfall/"
CHROMIUM_DESKTOP_IDS = ["google-chrome", "google-chrome-beta", "chromium", "chromium-browser", "brave-browser",
                        "microsoft-edge", "vivaldi-stable", "code", "code-insiders", "cursor", "codium", "slack",
                        "discord", "obsidian", "signal-desktop", "spotify"]
FLAG = "--force-renderer-accessibility"


def _ask(question: str, assume_yes: bool) -> bool:
    if assume_yes:
        print(f"{question} yes")
        return True
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _gsettings(*args: str) -> Optional[str]:
    if not shutil.which("gsettings"):
        return None
    r = subprocess.run(["gsettings", *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _launcher_command() -> str:
    exe = shutil.which("waterfall")
    if exe:
        return exe
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return f"env PYTHONPATH={root} {sys.executable} -m waterfall"


def _install_extension() -> str:
    src = os.path.join(os.path.dirname(__file__), "platform", "linux", "gnome_extension", EXT_UUID)
    dest = os.path.join(os.path.expanduser("~/.local/share/gnome-shell/extensions"), EXT_UUID)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    current = _gsettings("get", "org.gnome.shell", "enabled-extensions") or "@as []"
    try:
        enabled: List[str] = ast.literal_eval(current.replace("@as ", ""))
    except (ValueError, SyntaxError):
        enabled = []
    if EXT_UUID not in enabled:
        enabled.append(EXT_UUID)
        _gsettings("set", "org.gnome.shell", "enabled-extensions", str(enabled))
    if shutil.which("gnome-extensions"):
        subprocess.run(["gnome-extensions", "enable", EXT_UUID], capture_output=True)
    return dest


def _install_keybinding(binding: str) -> None:
    schema = "org.gnome.settings-daemon.plugins.media-keys"
    current = _gsettings("get", schema, "custom-keybindings") or "@as []"
    try:
        paths: List[str] = ast.literal_eval(current.replace("@as ", ""))
    except (ValueError, SyntaxError):
        paths = []
    if KEYBINDING_PATH not in paths:
        paths.append(KEYBINDING_PATH)
        _gsettings("set", schema, "custom-keybindings", str(paths))
    rel = f"{schema}.custom-keybinding:{KEYBINDING_PATH}"
    _gsettings("set", rel, "name", APP_NAME)
    _gsettings("set", rel, "command", f"{_launcher_command()} toggle")
    _gsettings("set", rel, "binding", binding)


def _install_launcher() -> str:
    apps = os.path.expanduser("~/.local/share/applications")
    os.makedirs(apps, exist_ok=True)
    icon = os.path.join(os.path.dirname(__file__), "resources", "waterfall.svg")
    path = os.path.join(apps, "waterfall.desktop")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"""[Desktop Entry]
Type=Application
Name={APP_NAME}
Comment=An AI that uses your computer
Exec={_launcher_command()}
Icon={icon}
Terminal=false
Categories=Utility;
StartupNotify=false
""")
    return path


def _chromium_overrides() -> List[str]:
    """Copies of installed Chromium/Electron launchers that add --force-renderer-accessibility (they expose
    their web content to accessibility only when asked)."""
    made = []
    user_apps = os.path.expanduser("~/.local/share/applications")
    os.makedirs(user_apps, exist_ok=True)
    dirs = ["/usr/share/applications", "/var/lib/snapd/desktop/applications", "/var/lib/flatpak/exports/share/applications",
            os.path.expanduser("~/.local/share/flatpak/exports/share/applications")]
    for did in CHROMIUM_DESKTOP_IDS:
        target = os.path.join(user_apps, did + ".desktop")
        source = None
        for d in dirs:
            p = os.path.join(d, did + ".desktop")
            if os.path.exists(p):
                source = p
                break
        if os.path.exists(target):
            source = target
        if source is None:
            continue
        with open(source, encoding="utf-8") as f:
            lines = f.read().splitlines()
        changed = False
        out = []
        for line in lines:
            if line.startswith("Exec=") and FLAG not in line:
                parts = line[5:].split(" ", 1)
                line = "Exec=" + parts[0] + f" {FLAG}" + (" " + parts[1] if len(parts) > 1 else "")
                changed = True
            out.append(line)
        if changed:
            with open(target, "w", encoding="utf-8") as f:
                f.write("\n".join(out) + "\n")
            made.append(target)
    return made


def run_setup(assume_yes: bool = False) -> int:
    if not sys.platform.startswith("linux"):
        print("Nothing to set up on this system: Windows UI Automation and input work without changes.")
        return 0
    gnome = "gnome" in os.environ.get("XDG_CURRENT_DESKTOP", "").lower() or "ubuntu" in os.environ.get(
        "XDG_CURRENT_DESKTOP", "").lower()
    print(f"{APP_NAME} setup — each change is optional and can be undone.\n")

    a11y = _gsettings("get", "org.gnome.desktop.interface", "toolkit-accessibility")
    if a11y is not None and a11y != "true":
        print("1. Accessibility: apps describe their buttons and fields to assistive tools only when it is on.")
        if _ask("   Turn on desktop accessibility (org.gnome.desktop.interface toolkit-accessibility)?", assume_yes):
            _gsettings("set", "org.gnome.desktop.interface", "toolkit-accessibility", "true")
            print("   Done. Apps started from now on expose their elements.\n")
    else:
        print("1. Accessibility is already on.\n")

    if gnome:
        print("2. GNOME helper extension: tells Waterfall which window is in front and where windows are (GNOME on")
        print("   Wayland gives apps no other way to know). It only answers Waterfall's questions on the session bus.")
        if _ask("   Install and enable the Waterfall Helper extension?", assume_yes):
            dest = _install_extension()
            print(f"   Installed to {dest}. Log out and back in once to activate it (GNOME loads new extensions")
            print("   only at login on Wayland).\n")
        print("3. Keyboard shortcut to show the command bar from anywhere.")
        if _ask("   Add the shortcut Ctrl+Alt+Space → waterfall toggle?", assume_yes):
            _install_keybinding("<Control><Alt>space")
            print("   Done (Settings → Keyboard → Custom Shortcuts lists it).\n")

    print("4. App launcher entry (so Waterfall shows up in your app grid).")
    if _ask("   Add Waterfall to your applications?", assume_yes):
        print(f"   Added {_install_launcher()}\n")

    print("5. Chrome, VS Code and other Chromium/Electron apps hide their page content from accessibility unless")
    print(f"   started with {FLAG}. Waterfall adds it when it opens them itself; this makes your own launchers")
    print("   add it too (copies in ~/.local/share/applications; delete them to undo).")
    if _ask("   Create those launcher copies?", assume_yes):
        made = _chromium_overrides()
        print("   " + ("\n   ".join(made) if made else "No Chromium/Electron launchers found.") + "\n")
        print("   Restart those apps for it to take effect.")

    if not shutil.which("wl-copy") and not shutil.which("xclip"):
        print("\nNote: install wl-clipboard (or xclip) so Waterfall can paste long or non-English text:")
        print("   sudo apt install wl-clipboard")
    print("\nSetup finished. Run `waterfall doctor` to check what works.")
    return 0
