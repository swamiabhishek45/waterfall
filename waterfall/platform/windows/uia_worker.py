"""UI Automation reader and actor for Windows, run in its own process
(`python -m waterfall.platform.windows.uia_worker`), so a hung app can never block Waterfall: the parent
kills and restarts this process when a request takes too long.

The tree is read level by level with cached property batches (`FindAllBuildCache` on each container: one
cross-process call returns all its children with every property we need), under a time budget.
Coordinates are physical screen pixels (the process is per-monitor DPI aware).

Same JSON-lines protocol and snapshot shape as the Linux AT-SPI worker.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
import traceback

from waterfall.core import tree

ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # per-monitor v2

import comtypes  # noqa: E402
import comtypes.client  # noqa: E402

comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
comtypes.client.GetModule("UIAutomationCore.dll")
from comtypes.gen import UIAutomationClient as UIA  # noqa: E402

P_RUNTIME_ID = 30000
P_BOUNDS = 30001
P_CONTROL_TYPE = 30003
P_NAME = 30005
P_HAS_FOCUS = 30008
P_FOCUSABLE = 30009
P_ENABLED = 30010
P_AUTOMATION_ID = 30011
P_CLASS = 30012
P_HELP = 30013
P_IS_PASSWORD = 30019
P_HWND = 30020
P_OFFSCREEN = 30022
P_FRAMEWORK = 30024
P_INVOKE_AVAILABLE = 30031
P_VALUE_AVAILABLE = 30043
P_VALUE = 30045
P_VALUE_READONLY = 30046
P_RANGE_VALUE = 30047
P_EXPAND_STATE = 30070
P_SELECTED = 30079
P_TOGGLE_STATE = 30086
P_LEGACY_STATE = 30096
P_IS_DIALOG = 30174

PROPS = [P_RUNTIME_ID, P_BOUNDS, P_CONTROL_TYPE, P_NAME, P_HAS_FOCUS, P_FOCUSABLE, P_ENABLED, P_CLASS, P_HELP,
         P_IS_PASSWORD, P_OFFSCREEN, P_FRAMEWORK, P_INVOKE_AVAILABLE, P_VALUE_AVAILABLE, P_VALUE, P_RANGE_VALUE,
         P_EXPAND_STATE, P_SELECTED, P_TOGGLE_STATE, P_IS_DIALOG, P_HWND, P_LEGACY_STATE]

TREE_SCOPE_ELEMENT, TREE_SCOPE_CHILDREN = 1, 2
STATE_SYSTEM_DEFAULT = 0x100

CT = {
    50000: "AXButton", 50001: "AXGroup", 50002: "AXCheckBox", 50003: "AXComboBox", 50004: "AXTextField",
    50005: "AXLink", 50006: "AXImage", 50007: "AXRow", 50008: "AXList", 50009: "AXMenu", 50010: "AXMenuBar",
    50011: "AXMenuItem", 50012: "AXProgressIndicator", 50013: "AXRadioButton", 50014: "AXScrollBar",
    50015: "AXSlider", 50016: "AXIncrementor", 50017: "AXGroup", 50018: "AXTabGroup", 50019: "AXTab",
    50020: "AXStaticText", 50021: "AXToolbar", 50022: "AXHelpTag", 50023: "AXOutline", 50024: "AXRow",
    50025: "AXGroup", 50026: "AXGroup", 50027: "AXGroup", 50028: "AXTable", 50029: "AXRow", 50030: "AXTextArea",
    50031: "AXMenuButton", 50032: "AXWindow", 50033: "AXGroup", 50034: "AXGroup", 50035: "AXButton",
    50036: "AXTable", 50037: "AXGroup", 50038: "AXGroup", 50039: "AXGroup", 50040: "AXToolbar",
}
LEAF = tree.LEAF
CHILD_LABEL = tree.CHILD_LABEL
MAX_VISITS = 4000
MAX_DEPTH = 30
VALUE_LIMIT = 400


class Reader:
    def __init__(self):
        self.uia = comtypes.client.CreateObject(UIA.CUIAutomation8 if hasattr(UIA, "CUIAutomation8") else UIA.CUIAutomation,
                                                interface=UIA.IUIAutomation)
        self.cr = self.uia.CreateCacheRequest()
        for p in PROPS:
            self.cr.AddProperty(p)
        self.cr.TreeScope = TREE_SCOPE_ELEMENT
        self.control_view = self.uia.ControlViewCondition
        self.cr.TreeFilter = self.control_view
        self.refs = {}
        self.prev_refs = {}

    # MARK: Helpers

    def _p(self, el, pid, default=None):
        try:
            v = el.GetCachedPropertyValue(pid)
        except Exception:  # noqa: BLE001
            return default
        return default if v is None else v

    def _rid(self, el):
        rid = self._p(el, P_RUNTIME_ID)
        if rid is None:
            try:
                rid = el.GetRuntimeId()
            except Exception:  # noqa: BLE001
                return None
        try:
            return ".".join(str(int(x)) for x in rid)
        except TypeError:
            return None

    def _ax(self, el, depth):
        ct = self._p(el, P_CONTROL_TYPE, 0)
        ax = CT.get(ct, "AXGroup")
        if ct == 50004 and self._p(el, P_IS_PASSWORD, False):
            return "AXSecureTextField"
        if ct == 50030:
            fw = (self._p(el, P_FRAMEWORK, "") or "").lower()
            return "AXWebArea" if fw in ("chrome", "gecko", "webview", "edgehtml") else "AXTextArea"
        if ct == 50032 and depth > 0 and (self._p(el, P_IS_DIALOG, False) or self._p(el, P_CLASS, "") == "#32770"):
            return "AXDialog"
        if ct == 50032 and self._p(el, P_CLASS, "") == "#32768":
            return "AXMenu"
        return ax

    def _bounds(self, el):
        r = self._p(el, P_BOUNDS)
        try:
            if hasattr(r, "left"):
                return [r.left, r.top, r.right - r.left, r.bottom - r.top]
            return [r[0], r[1], r[2], r[3]]
        except Exception:  # noqa: BLE001
            return None

    def _children(self, el):
        try:
            arr = el.FindAllBuildCache(TREE_SCOPE_CHILDREN, self.control_view, self.cr)
        except Exception:  # noqa: BLE001
            return []
        if arr is None:
            return []
        return [arr.GetElement(i) for i in range(arr.Length)]

    def _cached(self, el):
        try:
            return el.BuildUpdatedCache(self.cr)
        except Exception:  # noqa: BLE001
            return None

    def _element(self, ref):
        el = self.refs.get(ref) or self.prev_refs.get(ref)
        if el is None:
            raise RuntimeError("element is gone")
        return el

    def _state(self, el):
        """[low word, high word] in the AT-SPI bit layout the desktop decodes."""
        bits = 0

        def on(b):
            nonlocal bits
            bits |= 1 << b
        if self._p(el, P_ENABLED, True):
            on(8)
            on(24)
        if self._p(el, P_HAS_FOCUS, False):
            on(12)
        if self._p(el, P_FOCUSABLE, False):
            on(11)
        if not self._p(el, P_OFFSCREEN, False):
            on(25)
            on(30)
        if self._p(el, P_SELECTED, False):
            on(23)
        toggle = self._p(el, P_TOGGLE_STATE, None)
        if toggle is not None and toggle in (0, 1, 2) and self._p(el, P_CONTROL_TYPE, 0) in (50002, 50013, 50000):
            on(41)
            if toggle == 1:
                on(4)
        exp = self._p(el, P_EXPAND_STATE, None)
        if exp in (0, 1, 2):
            on(9)
            if exp in (1, 2):
                on(10)
        if self._p(el, P_VALUE_AVAILABLE, False) and not self._p(el, P_VALUE_READONLY, True):
            on(7)
        ct = self._p(el, P_CONTROL_TYPE, 0)
        if ct == 50030 and self._p(el, P_VALUE_AVAILABLE, False):
            on(17)
        low = bits & 0xFFFFFFFF
        high = (bits >> 32) & 0xFFFFFFFF
        try:
            legacy = int(self._p(el, P_LEGACY_STATE, 0) or 0)
            if legacy & STATE_SYSTEM_DEFAULT:
                high |= 1 << (39 - 32)
        except (TypeError, ValueError):
            pass
        return [low, high]

    # MARK: Snapshot

    def snapshot(self, req):
        started = time.monotonic()
        deadline = started + float(req.get("budget_ms", 250)) / 1000 + 0.15
        hwnd = int(req["hwnd"])
        root = self.uia.ElementFromHandleBuildCache(hwnd, self.cr)
        aux_hwnds = [int(h) for h in req.get("aux_hwnds") or []]
        roots = []
        for h in aux_hwnds:
            try:
                roots.append((self.uia.ElementFromHandleBuildCache(h, self.cr), True))
            except Exception:  # noqa: BLE001
                pass
        roots.append((root, False))
        self.prev_refs, self.refs = self.refs, {}
        nodes, order = {}, []
        frontier = []
        for el, aux in roots:
            rid = self._rid(el)
            if rid is None:
                continue
            frontier.append((el, rid, 0, None, aux))
        truncated = False
        visits = 0
        while frontier:
            if time.monotonic() > deadline or visits >= MAX_VISITS:
                truncated = True
                break
            el, rid, depth, parent, aux = frontier.pop(0)
            if rid in nodes:
                continue
            visits += 1
            ax = self._ax(el, depth)
            name = self._p(el, P_NAME, "") or ""
            st = self._state(el)
            showing = not self._p(el, P_OFFSCREEN, False) or depth == 0
            n = {"el": el, "ax": ax, "name": name, "desc": self._p(el, P_HELP, "") or "", "state": st,
                 "showing": showing, "children": [], "parent": parent, "depth": depth, "aux": aux,
                 "focusable": bool(self._p(el, P_FOCUSABLE, False)), "focused": bool(self._p(el, P_HAS_FOCUS, False)),
                 "selected": bool(self._p(el, P_SELECTED, False)),
                 "clickable": ax == "AXGroup" and bool(self._p(el, P_INVOKE_AVAILABLE, False)),
                 "value": None}
            if ax in ("AXTextField", "AXTextArea", "AXComboBox", "AXCell", "AXStaticText"):
                v = self._p(el, P_VALUE)
                if isinstance(v, str) and v:
                    n["value"] = v[:VALUE_LIMIT + 1]
                    n["value_length"] = len(v)
            elif ax in ("AXSlider", "AXIncrementor", "AXProgressIndicator"):
                v = self._p(el, P_RANGE_VALUE)
                if v is not None:
                    n["value"] = "%g" % v
            nodes[rid] = n
            order.append(rid)
            self.refs[rid] = el
            if not showing or depth >= MAX_DEPTH:
                continue
            if ax in LEAF and (name or ax not in CHILD_LABEL):
                continue
            if ax == "AXMenuItem" and not n["selected"] and self._p(el, P_EXPAND_STATE, None) != 1 and name:
                continue
            kids = self._children(el)
            limit = 600 if ax in ("AXList", "AXTable", "AXOutline", "AXWebArea") else 2000
            for c in kids[:limit]:
                crid = self._rid(c)
                if crid is None or crid in nodes:
                    continue
                n["children"].append(crid)
                frontier.append((c, crid, depth + 1, rid, aux))
        # Children lists only name visited nodes.
        for n in nodes.values():
            n["children"] = [c for c in n["children"] if c in nodes]
        cands = tree.annotate(nodes, order)[:1500]
        out = []
        for c in cands:
            n = nodes[c["key"]]
            b = self._bounds(n["el"])
            if not b:
                continue
            value = n.get("value") if c["role"] != "AXSecureTextField" else None
            out.append({"ref": c["key"], "ax": c["role"], "name": c["label"], "desc": n["desc"], "state": n["state"],
                        "extents": b, "value": value, "value_length": n.get("value_length") if value else None,
                        "parent": n["parent"], "depth": n["depth"], "aux": n["aux"], "tier": c["tier"],
                        "layer": c["layer"], "dialog": c["dialog"], "menubar_item": c["menubar_item"],
                        "in_menu": c["in_menu"]})
        return {"found": True, "title": self._p(root, P_NAME, "") or "", "extents": self._bounds(root),
                "elements": out, "truncated": truncated, "visits": visits,
                "ms": int((time.monotonic() - started) * 1000)}

    # MARK: Actions

    def press(self, req):
        el = self._element(req["ref"])
        for getter in (self._invoke, self._toggle, self._select, self._expand, self._legacy):
            try:
                if getter(el):
                    return {"done": True}
            except Exception:  # noqa: BLE001
                continue
        return {"done": False}

    def _pattern(self, el, pid, iface):
        p = el.GetCurrentPattern(pid)
        if not p:
            return None
        return p.QueryInterface(iface)

    def _invoke(self, el):
        p = self._pattern(el, 10000, UIA.IUIAutomationInvokePattern)
        if p is None:
            return False
        p.Invoke()
        return True

    def _toggle(self, el):
        p = self._pattern(el, 10015, UIA.IUIAutomationTogglePattern)
        if p is None:
            return False
        p.Toggle()
        return True

    def _select(self, el):
        p = self._pattern(el, 10010, UIA.IUIAutomationSelectionItemPattern)
        if p is None:
            return False
        p.Select()
        return True

    def _expand(self, el):
        p = self._pattern(el, 10005, UIA.IUIAutomationExpandCollapsePattern)
        if p is None:
            return False
        p.Expand()
        return True

    def _legacy(self, el):
        p = self._pattern(el, 10018, UIA.IUIAutomationLegacyIAccessiblePattern)
        if p is None:
            return False
        p.DoDefaultAction()
        return True

    def grab_focus(self, req):
        el = self._element(req["ref"])
        el.SetFocus()
        return True

    def set_text(self, req):
        el = self._element(req["ref"])
        try:
            p = self._pattern(el, 10002, UIA.IUIAutomationValuePattern)
            if p is None:
                return {"done": False, "error": "the field doesn't accept text this way"}
            p.SetValue(req["text"])
            return {"done": True}
        except Exception as e:  # noqa: BLE001
            return {"done": False, "error": str(e)[:200]}

    def get_text(self, req):
        el = self._element(req["ref"])
        try:
            p = self._pattern(el, 10002, UIA.IUIAutomationValuePattern)
            return {"text": p.CurrentValue if p is not None else None}
        except Exception:  # noqa: BLE001
            return {"text": None}

    def node(self, req):
        try:
            el = self._cached(self._element(req["ref"]))
        except RuntimeError:
            return None
        if el is None:
            return None
        b = self._bounds(el)
        return {"ax": self._ax(el, 1), "name": self._p(el, P_NAME, "") or "", "state": self._state(el),
                "extents": b}

    def ancestors(self, req):
        el = self._element(req["ref"])
        walker = self.uia.ControlViewWalker
        chain = []
        cur = el
        for _ in range(40):
            try:
                cur = walker.GetParentElementBuildCache(cur, self.cr)
            except Exception:  # noqa: BLE001
                break
            if not cur:
                break
            rid = self._rid(cur)
            if rid is None or self._p(cur, P_CONTROL_TYPE, 0) == 0:
                break
            self.refs.setdefault(rid, cur)
            chain.append((rid, self._ax(cur, 1)))
            if self._p(cur, P_HWND, 0) and self._p(cur, P_CONTROL_TYPE, 0) == 50032 and not self._p(cur, P_IS_DIALOG, False):
                break
        return chain

    def focused(self, req):
        try:
            el = self.uia.GetFocusedElementBuildCache(self.cr)
        except Exception:  # noqa: BLE001
            return {"focused": None}
        if not el:
            return {"focused": None}
        rid = self._rid(el)
        if rid is None:
            return {"focused": None}
        self.refs.setdefault(rid, el)
        chain = self.ancestors({"ref": rid})
        try:
            pid = int(el.CurrentProcessId)
        except Exception:  # noqa: BLE001
            pid = 0
        return {"pid": pid, "focused": {"ref": rid, "ax": self._ax(el, 1), "name": self._p(el, P_NAME, "") or "",
                                        "state": self._state(el), "extents": self._bounds(el),
                                        "ancestors": [c[0] for c in chain],
                                        "ancestor_roles": [c[1] for c in chain]}}

    def ping(self, req):
        return {"pid": os.getpid()}


def main():
    reader = None
    err = None
    try:
        reader = Reader()
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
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
                raise RuntimeError(f"UI Automation unavailable: {err}")
            cmd = req.get("cmd", "")
            fn = getattr(reader, cmd, None)
            if fn is None or cmd.startswith("_"):
                raise RuntimeError("unknown command")
            result = fn(req)
            out.write(json.dumps({"id": rid, "ok": True, "result": result}) + "\n")
        except Exception as e:  # noqa: BLE001
            out.write(json.dumps({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}",
                                  "trace": traceback.format_exc()[-800:]}) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
