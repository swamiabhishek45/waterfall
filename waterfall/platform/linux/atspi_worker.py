"""AT-SPI reader and actor, run in its own process (`python -m waterfall.platform.linux.atspi_worker`).

Talks to the accessibility bus directly over D-Bus with pipelined (asynchronous) calls, so reading a
few hundred nodes takes tens of milliseconds, and a hung application can never block the app: the parent
kills and restarts this process when a request takes too long.

Protocol: one JSON object per line on stdin (`{"id": 1, "cmd": "snapshot", ...}`), one JSON reply per
line on stdout (`{"id": 1, "ok": true, "result": ...}`).
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import gi

from gi.repository import Gio, GLib  # noqa: E402

from waterfall.core import tree  # noqa: E402

ACC = "org.a11y.atspi.Accessible"
COMP = "org.a11y.atspi.Component"
PROPS = "org.freedesktop.DBus.Properties"
NULL_PATH = "/org/a11y/atspi/null"

# AT-SPI states (bit numbers in the 64-bit state set).
S_ACTIVE, S_CHECKED, S_EDITABLE, S_ENABLED, S_EXPANDED = 1, 4, 7, 8, 10
S_FOCUSABLE, S_FOCUSED, S_MODAL, S_MULTI_LINE, S_PRESSED = 11, 12, 16, 17, 20
S_SELECTED, S_SENSITIVE, S_SHOWING, S_SINGLE_LINE, S_VISIBLE = 23, 24, 25, 26, 30
S_INDETERMINATE, S_CHECKABLE, S_HAS_POPUP, S_READ_ONLY = 32, 41, 42, 43

# AT-SPI role number → the AX vocabulary the core uses.
ROLE_MAP = {
    2: "AXSheet", 7: "AXCheckBox", 8: "AXMenuItem", 9: "AXColorWell", 10: "AXCell", 11: "AXComboBox",
    12: "AXTextField", 15: "AXSlider", 16: "AXDialog", 19: "AXDialog", 23: "AXWindow", 26: "AXImage",
    27: "AXImage", 29: "AXStaticText", 31: "AXList", 32: "AXCell", 33: "AXMenu", 34: "AXMenuBar",
    35: "AXMenuItem", 37: "AXTab", 38: "AXTabGroup", 40: "AXSecureTextField", 41: "AXMenu",
    42: "AXProgressIndicator", 43: "AXButton", 44: "AXRadioButton", 45: "AXMenuItem", 48: "AXScrollBar",
    49: "AXScrollArea", 51: "AXSlider", 52: "AXIncrementor", 55: "AXTable", 56: "AXCell", 57: "AXCell",
    58: "AXCell", 60: "AXTextArea", 61: "AXTextField", 62: "AXCheckBox", 63: "AXToolbar", 64: "AXHelpTag",
    65: "AXOutline", 66: "AXOutline", 69: "AXWindow", 73: "AXStaticText", 76: "AXComboBox",
    79: "AXTextField", 81: "AXStaticText", 82: "AXWebArea", 83: "AXHeading", 88: "AXLink", 90: "AXRow",
    91: "AXRow", 94: "AXTextArea", 95: "AXWebArea", 98: "AXList", 101: "AXGroup", 102: "AXGroup",
    103: "AXLevelIndicator", 114: "AXSlider", 116: "AXStaticText", 122: "AXStaticText", 123: "AXStaticText",
    129: "AXMenuButton", 6: "AXGroup", 18: "AXGroup", 39: "AXGroup", 85: "AXGroup", 99: "AXGroup",
    20: "AXGroup", 25: "AXGroup", 46: "AXGroup", 68: "AXGroup", 75: "AXApplication", 28: "AXWindow",
    71: "AXGroup", 72: "AXGroup", 97: "AXStaticText", 109: "AXGroup", 110: "AXGroup", 87: "AXGroup",
    5: "AXGroup", 50: "AXSplitter", 54: "AXStaticText", 53: "AXSplitGroup",
}
INTERACTIVE = {"AXButton", "AXCheckBox", "AXRadioButton", "AXTextField", "AXTextArea", "AXSecureTextField",
               "AXComboBox", "AXSlider", "AXIncrementor", "AXMenuItem", "AXMenuBarItem", "AXTab", "AXLink",
               "AXMenuButton", "AXPopUpButton", "AXColorWell", "AXDisclosureTriangle", "AXSwitch"}
LEAF = INTERACTIVE - {"AXMenuItem", "AXMenuBarItem", "AXComboBox", "AXMenuButton", "AXPopUpButton"}
STRUCTURE = {"AXRow", "AXHeading", "AXCell", "AXImage"}
TEXT = {"AXStaticText"}
VALUE_ROLES = {"AXTextField", "AXTextArea", "AXComboBox", "AXSlider", "AXIncrementor", "AXProgressIndicator",
               "AXLevelIndicator", "AXSecureTextField"}
CHILD_LABEL = {"AXButton", "AXLink", "AXMenuItem", "AXTab", "AXCheckBox", "AXRadioButton", "AXMenuButton",
               "AXCell", "AXRow", "AXPopUpButton", "AXComboBox"}
LAYER_ROLES = {"AXMenu": "menu", "AXSheet": "dialog", "AXDialog": "dialog"}

MAX_VISITS = 4000
MAX_DEPTH = 30
VALUE_LIMIT = 400
CALL_TIMEOUT_MS = 400


def has(state, bit):
    word = state[0] if bit < 32 else (state[1] if len(state) > 1 else 0)
    return bool(word & (1 << (bit % 32)))


class Bus:
    def __init__(self):
        session = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        addr = session.call_sync("org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus", "GetAddress", None, None, 0, 2000,
                                 None).unpack()[0]
        self.conn = Gio.DBusConnection.new_for_address_sync(
            addr, Gio.DBusConnectionFlags.AUTHENTICATION_CLIENT | Gio.DBusConnectionFlags.MESSAGE_BUS_CONNECTION,
            None, None)
        self.ctx = GLib.MainContext.default()
        self.session = session

    def call(self, dest, path, iface, method, args=None, timeout=CALL_TIMEOUT_MS):
        return self.conn.call_sync(dest, path, iface, method, args, None, 0, timeout, None).unpack()

    def batch(self, calls, deadline=None):
        """Runs (dest, path, iface, method, args) calls concurrently; returns unpacked results (None on error)."""
        results = [None] * len(calls)
        pending = [len(calls)]
        if not calls:
            return results

        def done(conn, res, i):
            try:
                results[i] = conn.call_finish(res).unpack()
            except Exception:  # noqa: BLE001
                results[i] = None
            pending[0] -= 1

        for i, (dest, path, iface, method, args) in enumerate(calls):
            self.conn.call(dest, path, iface, method, args, None, 0, CALL_TIMEOUT_MS, None, done, i)
        limit = deadline if deadline is not None else time.monotonic() + CALL_TIMEOUT_MS / 1000 + 0.1
        while pending[0] > 0:
            if time.monotonic() > limit + 0.5:
                break
            self.ctx.iteration(True)
        return results


def acc_calls(bus, path):
    return [(bus, path, ACC, "GetChildren", None), (bus, path, ACC, "GetRole", None),
            (bus, path, ACC, "GetState", None),
            (bus, path, PROPS, "Get", GLib.Variant("(ss)", (ACC, "Name"))),
            (bus, path, PROPS, "Get", GLib.Variant("(ss)", (ACC, "Description")))]


class Reader:
    def __init__(self):
        self.bus = Bus()
        self.apps_cache = (0.0, [])

    # MARK: Apps and windows

    def apps(self):
        t, apps = self.apps_cache
        if time.monotonic() - t < 2.0 and apps:
            return apps
        reg = self.bus.call("org.a11y.atspi.Registry", "/org/a11y/atspi/accessible/root", ACC, "GetChildren")[0]
        calls = []
        for b, p in reg:
            calls.append((b, p, PROPS, "Get", GLib.Variant("(ss)", (ACC, "Name"))))
            calls.append((b, p, ACC, "GetChildren", None))
            calls.append((b, "/org/a11y/atspi/accessible/root", "org.a11y.atspi.Application", "GetApplicationBusAddress", None))
        res = self.bus.batch(calls)
        pids = self.bus.batch([("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus",
                                "GetConnectionUnixProcessID", GLib.Variant("(s)", (b,))) for b, _ in reg])
        out = []
        for i, (b, p) in enumerate(reg):
            name = res[3 * i][0] if res[3 * i] else ""
            wins = res[3 * i + 1][0] if res[3 * i + 1] else []
            pid = pids[i][0] if pids[i] else 0
            out.append({"bus": b, "path": p, "name": name, "pid": pid,
                        "windows": [(wb, wp) for wb, wp in wins if not wp.endswith("/null")]})
        self.apps_cache = (time.monotonic(), out)
        return out

    def find_window(self, pid=None, title=None, wm_class=None):
        """The active window (AT-SPI ACTIVE state), preferring the app with `pid` when given."""
        apps = [a for a in self.apps() if a["name"] not in ("gnome-shell", "mutter-x11-frames")]
        calls, owners = [], []
        for a in apps:
            for w in a["windows"]:
                calls.append((w[0], w[1], ACC, "GetState", None))
                calls.append((w[0], w[1], PROPS, "Get", GLib.Variant("(ss)", (ACC, "Name"))))
                calls.append((w[0], w[1], ACC, "GetRole", None))
                owners.append((a, w))
        res = self.bus.batch(calls)
        candidates = []
        for i, (a, w) in enumerate(owners):
            st = res[3 * i][0] if res[3 * i] else [0, 0]
            nm = res[3 * i + 1][0] if res[3 * i + 1] else ""
            role = res[3 * i + 2][0] if res[3 * i + 2] else 0
            candidates.append({"app": a, "win": w, "state": st, "title": nm, "role": role})
        active = [c for c in candidates if has(c["state"], S_ACTIVE)]
        if pid:
            same = [c for c in candidates if c["app"]["pid"] == pid]
            act_same = [c for c in same if has(c["state"], S_ACTIVE)]
            if act_same:
                return act_same[0], candidates
            if title:
                titled = [c for c in same if c["title"] and (c["title"] == title or title.startswith(c["title"])
                                                            or c["title"].startswith(title))]
                if titled:
                    return titled[0], candidates
            showing = [c for c in same if has(c["state"], S_SHOWING)]
            if showing:
                return showing[0], candidates
        if active:
            return active[0], candidates
        return None, candidates

    # MARK: Snapshot

    def snapshot(self, req):
        started = time.monotonic()
        budget = float(req.get("budget_ms", 250)) / 1000
        deadline = started + budget
        coord = int(req.get("coord", 0))
        found, all_windows = self.find_window(req.get("pid"), req.get("title"), req.get("wm_class"))
        if found is None:
            return {"found": False, "apps": [a["name"] for a in self.apps() if a["windows"]]}
        app = found["app"]
        win = found["win"]
        roots = [(win, None)]
        # Open menus and dialogs of the same app live in separate top-level windows.
        for c in all_windows:
            if c["app"] is app and c["win"] != win and has(c["state"], S_SHOWING) and has(c["state"], S_VISIBLE):
                roots.insert(0, (c["win"], "aux"))
        nodes = {}
        order = []
        frontier = [(w[0], w[1], 0, None, kind == "aux") for w, kind in roots]
        visits = 0
        truncated = False
        while frontier and visits < MAX_VISITS:
            if time.monotonic() > deadline:
                truncated = True
                break
            batch = frontier[:400]
            frontier = frontier[400:]
            calls = []
            for (b, p, _, _, _) in batch:
                calls.extend(acc_calls(b, p))
            res = self.bus.batch(calls, deadline + 0.2)
            nxt = []
            for k, (b, p, depth, parent, aux) in enumerate(batch):
                r = res[5 * k: 5 * k + 5]
                if r[1] is None:
                    continue
                visits += 1
                children = r[0][0] if r[0] else []
                role = r[1][0]
                state = r[2][0] if r[2] else [0, 0]
                name = r[3][0] if r[3] else ""
                desc = r[4][0] if r[4] else ""
                key = (b, p)
                if key in nodes:
                    continue
                n = {"bus": b, "path": p, "role": role, "state": list(state), "name": name or "", "desc": desc or "",
                     "children": [(cb, cp) for cb, cp in children if not cp.endswith("/null")],
                     "depth": depth, "parent": parent, "aux": aux}
                nodes[key] = n
                order.append(key)
                if aux and parent is None and role not in (33, 41, 16, 2, 19, 31, 98, 69, 23, 28, 64):
                    continue
                showing = has(state, S_SHOWING) or depth == 0
                ax = ROLE_MAP.get(role, "AXGroup")
                if not showing or depth >= MAX_DEPTH:
                    continue
                if ax in LEAF and (name or ax not in CHILD_LABEL):
                    continue
                if ax in ("AXMenuItem",) and not has(state, S_SELECTED) and not has(state, S_EXPANDED) and name:
                    continue
                limit = 600 if ax in ("AXList", "AXTable", "AXOutline", "AXWebArea") else 2000
                for cb, cp in n["children"][:limit]:
                    nxt.append((cb, cp, depth + 1, key, aux))
            frontier = nxt + frontier
            if len(nodes) >= MAX_VISITS:
                truncated = True
        # Candidates: labels, layers and dialog texts from the walked tree.
        tree_nodes = {}
        for key in order:
            n = nodes[key]
            st = n["state"]
            tree_nodes[key] = {
                "ax": ROLE_MAP.get(n["role"], "AXGroup"), "name": n["name"], "desc": n["desc"],
                "showing": has(st, S_SHOWING), "selected": has(st, S_SELECTED), "focused": has(st, S_FOCUSED),
                "focusable": has(st, S_FOCUSABLE), "clickable": n["role"] in (101, 102) and has(st, S_FOCUSABLE),
                "children": [c for c in n["children"] if c in nodes], "parent": n["parent"],
                "depth": n["depth"], "aux": n["aux"]}
            if n["role"] == 40 or (has(st, S_EDITABLE) and n["role"] in (61, 79) and n["name"].lower().startswith("pass")):
                tree_nodes[key]["ax"] = "AXSecureTextField"
        cands = tree.annotate(tree_nodes, order)[:1500]
        calls = []
        for c in cands:
            b, p = c["key"]
            calls.append((b, p, COMP, "GetExtents", GLib.Variant("(u)", (coord,))))
        ext = self.bus.batch(calls, time.monotonic() + 0.4)
        win_ext = self.bus.batch([(win[0], win[1], COMP, "GetExtents", GLib.Variant("(u)", (coord,))),
                                  (win[0], win[1], COMP, "GetExtents", GLib.Variant("(u)", (0,)))])
        # Values of fields and sliders (never of password fields).
        vcalls, vkeys = [], []
        for c in cands:
            key, ax = c["key"], c["role"]
            if ax in ("AXTextField", "AXTextArea", "AXComboBox"):
                vcalls.append((key[0], key[1], "org.a11y.atspi.Text", "GetText", GLib.Variant("(ii)", (0, VALUE_LIMIT + 1))))
                vcalls.append((key[0], key[1], PROPS, "Get", GLib.Variant("(ss)", ("org.a11y.atspi.Text", "CharacterCount"))))
                vkeys.append(key)
            elif ax in ("AXSlider", "AXIncrementor", "AXProgressIndicator", "AXLevelIndicator"):
                vcalls.append((key[0], key[1], PROPS, "Get", GLib.Variant("(ss)", ("org.a11y.atspi.Value", "CurrentValue"))))
                vcalls.append((key[0], key[1], PROPS, "Get", GLib.Variant("(ss)", ("org.a11y.atspi.Value", "Text"))))
                vkeys.append(key)
        vres = self.bus.batch(vcalls, time.monotonic() + 0.3)
        values = {}
        for i, key in enumerate(vkeys):
            a, b = vres[2 * i], vres[2 * i + 1]
            ax = ROLE_MAP.get(nodes[key]["role"], "AXGroup")
            if ax in ("AXSlider", "AXIncrementor", "AXProgressIndicator", "AXLevelIndicator"):
                txt = b[0] if b and b[0] else None
                num = a[0] if a else None
                values[key] = (txt or (None if num is None else ("%g" % num)), None)
            else:
                values[key] = (a[0] if a else None, b[0] if b else None)
        out = []
        for i, c in enumerate(cands):
            e = ext[i][0] if ext[i] else None
            if e is None:
                continue
            key = c["key"]
            n = nodes[key]
            v = values.get(key)
            out.append({"bus": key[0], "path": key[1], "role": n["role"], "ax": c["role"], "name": c["label"],
                        "desc": n["desc"], "state": n["state"], "extents": list(e),
                        "value": v[0] if v else None, "value_length": v[1] if v else None,
                        "parent": list(n["parent"]) if n["parent"] else None, "depth": n["depth"],
                        "aux": n["aux"], "tier": c["tier"], "layer": c["layer"], "dialog": c["dialog"],
                        "menubar_item": c["menubar_item"], "in_menu": c["in_menu"]})
        # Names of all nodes for label-from-children lookups.
        return {"found": True, "app": app["name"], "pid": app["pid"], "app_bus": app["bus"],
                "window": {"bus": win[0], "path": win[1], "title": found["title"], "role": found["role"],
                           "extents": list(win_ext[0][0]) if win_ext[0] else None,
                           "screen_extents": list(win_ext[1][0]) if win_ext[1] else None,
                           "state": list(found["state"])},
                "elements": out, "truncated": truncated, "visits": visits,
                "ms": int((time.monotonic() - started) * 1000),
                "apps": sorted({c["app"]["name"] for c in all_windows if c["app"]["name"]})}

    # MARK: Actions

    def actions(self, req):
        b, p = req["bus"], req["path"]
        try:
            n = self.bus.call(b, p, PROPS, "Get", GLib.Variant("(ss)", ("org.a11y.atspi.Action", "NActions")))[0]
        except Exception:  # noqa: BLE001
            return []
        calls = [(b, p, "org.a11y.atspi.Action", "GetName", GLib.Variant("(i)", (i,))) for i in range(min(n, 10))]
        return [r[0] if r else "" for r in self.bus.batch(calls)]

    def do_action(self, req):
        b, p = req["bus"], req["path"]
        names = self.actions(req)
        wanted = req.get("names") or ["click", "press", "activate", "jump", "toggle", "select", "open"]
        index = None
        for w in wanted:
            for i, nm in enumerate(names):
                if nm.lower() == w:
                    index = i
                    break
            if index is not None:
                break
        if index is None:
            if not names or req.get("strict"):
                return {"done": False, "actions": names}
            index = 0
        ok = self.bus.call(b, p, "org.a11y.atspi.Action", "DoAction", GLib.Variant("(i)", (index,)), timeout=1500)[0]
        return {"done": bool(ok), "action": names[index]}

    def grab_focus(self, req):
        try:
            return bool(self.bus.call(req["bus"], req["path"], COMP, "GrabFocus", timeout=800)[0])
        except Exception:  # noqa: BLE001
            return False

    def set_text(self, req):
        b, p = req["bus"], req["path"]
        try:
            ok = self.bus.call(b, p, "org.a11y.atspi.EditableText", "SetTextContents",
                               GLib.Variant("(s)", (req["text"],)), timeout=1500)[0]
        except Exception as e:  # noqa: BLE001
            return {"done": False, "error": str(e)[:200]}
        return {"done": bool(ok)}

    def get_text(self, req):
        b, p = req["bus"], req["path"]
        r = self.bus.batch([(b, p, "org.a11y.atspi.Text", "GetText", GLib.Variant("(ii)", (0, int(req.get("limit", 2000))))),
                            (b, p, PROPS, "Get", GLib.Variant("(ss)", (ACC, "Name"))),
                            (b, p, ACC, "GetState", None), (b, p, ACC, "GetRole", None)])
        return {"text": r[0][0] if r[0] else None, "name": r[1][0] if r[1] else None,
                "state": list(r[2][0]) if r[2] else None, "role": r[3][0] if r[3] else None}

    def node(self, req):
        b, p = req["bus"], req["path"]
        r = self.bus.batch([(b, p, ACC, "GetRole", None), (b, p, ACC, "GetState", None),
                            (b, p, PROPS, "Get", GLib.Variant("(ss)", (ACC, "Name"))),
                            (b, p, COMP, "GetExtents", GLib.Variant("(u)", (int(req.get("coord", 0)),))),
                            (b, p, PROPS, "Get", GLib.Variant("(ss)", (ACC, "Parent")))])
        if r[0] is None:
            return None
        return {"role": r[0][0], "ax": ROLE_MAP.get(r[0][0], "AXGroup"), "state": list(r[1][0]) if r[1] else None,
                "name": r[2][0] if r[2] else "", "extents": list(r[3][0]) if r[3] else None,
                "parent": list(r[4][0]) if r[4] else None}

    def focused(self, req):
        """The focused element inside the active window of `pid` (or the active window), via Collection
        when the toolkit supports it, else a bounded walk."""
        found, _ = self.find_window(req.get("pid"), req.get("title"))
        if found is None:
            return None
        win = found["win"]
        rule = GLib.Variant("((aiia{ss}iaiiasib))", (([1 << S_FOCUSED, 0], 1, {}, 0, [], 0, [], 0, False),))
        try:
            res = self.bus.call(win[0], win[1], "org.a11y.atspi.Collection", "GetMatches",
                                GLib.Variant("((aiia{ss}iaiiasib)uib)", (rule.unpack()[0], 0, 1, True)), timeout=500)
            matches = [m for m in res[0] if not m[1].endswith("/null")]
        except Exception:  # noqa: BLE001
            matches = None
        if matches is None:
            # Bounded walk for the FOCUSED state.
            frontier, seen = [tuple(win)], 0
            matches = []
            while frontier and seen < 1500 and not matches:
                calls = []
                for b, p in frontier[:300]:
                    calls.append((b, p, ACC, "GetState", None))
                    calls.append((b, p, ACC, "GetChildren", None))
                res = self.bus.batch(calls)
                nxt = []
                for k, (b, p) in enumerate(frontier[:300]):
                    seen += 1
                    st = res[2 * k][0] if res[2 * k] else [0, 0]
                    if has(st, S_FOCUSED):
                        matches = [(b, p)]
                        break
                    if not has(st, S_SHOWING) and k > 0:
                        continue
                    ch = res[2 * k + 1][0] if res[2 * k + 1] else []
                    nxt.extend((cb, cp) for cb, cp in ch if not cp.endswith("/null"))
                frontier = nxt + frontier[300:]
        if not matches:
            return {"window": list(win), "focused": None}
        b, p = matches[0]
        info = self.node({"bus": b, "path": p, "coord": req.get("coord", 0)})
        chain = []
        cur = info.get("parent") if info else None
        for _ in range(40):
            if not cur or cur[1].endswith("/null") or cur[1] == "/org/a11y/atspi/accessible/root":
                break
            chain.append(list(cur))
            try:
                cur = list(self.bus.call(cur[0], cur[1], PROPS, "Get", GLib.Variant("(ss)", (ACC, "Parent")))[0])
            except Exception:  # noqa: BLE001
                break
        roles = self.bus.batch([(c[0], c[1], ACC, "GetRole", None) for c in chain]) if chain else []
        return {"window": list(win), "pid": found["app"]["pid"],
                "focused": {"bus": b, "path": p, **(info or {}), "ancestors": chain,
                            "ancestor_roles": [ROLE_MAP.get(x[0], "AXGroup") if x else None for x in roles]}}

    def ancestors(self, req):
        cur = [req["bus"], req["path"]]
        chain = []
        for _ in range(40):
            try:
                cur = list(self.bus.call(cur[0], cur[1], PROPS, "Get", GLib.Variant("(ss)", (ACC, "Parent")))[0])
            except Exception:  # noqa: BLE001
                break
            if not cur or cur[1].endswith("/null") or cur[1] == "/org/a11y/atspi/accessible/root":
                break
            chain.append(cur)
        return chain

    def ping(self, req):
        return {"pid": os.getpid()}

    def find_active(self, req):
        found, _ = self.find_window()
        if found is None:
            return None
        return {"app": found["app"]["name"], "pid": found["app"]["pid"], "title": found["title"]}

    def app_names(self, req):
        return [a["name"] for a in self.apps() if a["windows"] and a["name"] not in ("gnome-shell", "mutter-x11-frames")]


def main():
    reader = None
    err = None
    try:
        reader = Reader()
    except Exception as e:  # noqa: BLE001
        err = str(e)
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        rid = req.get("id")
        try:
            if reader is None:
                raise RuntimeError(f"accessibility bus unavailable: {err}")
            fn = getattr(reader, req.get("cmd", ""), None)
            if fn is None or req.get("cmd", "").startswith("_"):
                raise RuntimeError("unknown command")
            result = fn(req)
            out.write(json.dumps({"id": rid, "ok": True, "result": result}) + "\n")
        except Exception as e:  # noqa: BLE001
            out.write(json.dumps({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}",
                                  "trace": traceback.format_exc()[-800:]}) + "\n")
        out.flush()


if __name__ == "__main__":
    main()

_ = gi
