"""Turns a walked accessibility tree into the candidate elements of an observation: labels (own, from
children, or from the text inside an unlabeled row), the menu/sheet/dialog each element is in with that
dialog's text, menu-bar entries, and which texts only repeat a label. Platform independent: the Linux
AT-SPI and Windows UI Automation readers both feed it the same node shape.

A node is a dict: ax (AX-vocabulary role), name, desc, value (optional), showing, selected, focused,
children (keys), parent (key or None), depth, aux (in a secondary window). `order` lists keys
breadth-first, parents before children.
"""
from __future__ import annotations

import unicodedata
from typing import Any, Dict, Hashable, List, Optional, Sequence

from .observation import dialog_text

INTERACTIVE = {"AXButton", "AXCheckBox", "AXRadioButton", "AXTextField", "AXTextArea", "AXSecureTextField",
               "AXComboBox", "AXSlider", "AXIncrementor", "AXMenuItem", "AXMenuBarItem", "AXTab", "AXLink",
               "AXMenuButton", "AXPopUpButton", "AXColorWell", "AXDisclosureTriangle", "AXSwitch", "AXToggle"}
CHILD_LABEL = {"AXButton", "AXLink", "AXMenuItem", "AXMenuBarItem", "AXTab", "AXCheckBox", "AXRadioButton",
               "AXMenuButton", "AXPopUpButton", "AXCell", "AXSwitch", "AXToggle"}
VALUE_ROLES = {"AXTextField", "AXTextArea", "AXComboBox", "AXSlider", "AXIncrementor", "AXProgressIndicator",
               "AXLevelIndicator", "AXSecureTextField"}
LEAF = INTERACTIVE - {"AXMenuItem", "AXMenuBarItem", "AXComboBox", "AXMenuButton", "AXPopUpButton"}
MAX_LABEL_OWNER_DISTANCE = 3
MAX_DIALOG_TEXTS = 40

TIER_INTERACTIVE, TIER_STRUCTURE, TIER_TEXT = 0, 1, 2


def clean(text: Optional[str], limit: int = 160) -> str:
    """Collapses whitespace, drops invisible and private-use characters, caps the length."""
    if not text:
        return ""
    out: List[str] = []
    pending = False
    count = 0
    for ch in text:
        if ch.isspace() or ch == "￼":
            pending = bool(out)
            continue
        if unicodedata.category(ch) in ("Cc", "Cf", "Co", "Cs", "Cn"):
            continue
        if pending:
            out.append(" ")
            count += 1
            pending = False
        out.append(ch)
        count += 1
        if count >= limit:
            out.append("…")
            break
    return "".join(out)


def is_meaningful(text: str) -> bool:
    return any(ch.isalpha() or ch.isdigit() or unicodedata.numeric(ch, None) is not None for ch in text)


def is_duplicate(text: str, label: str) -> bool:
    """True if `text` only repeats (part of) an ancestor's label."""
    if not label:
        return False
    if text.lower() == label.lower():
        return True
    return len(text) >= 3 and len(label) <= 240 and text.lower() in label.lower()


def layer_of(ax: str) -> Optional[str]:
    return {"AXMenu": "menu", "AXPopover": "popover", "AXSheet": "sheet", "AXDialog": "dialog"}.get(ax)


MENU_OPENERS = {"AXPopUpButton", "AXMenuButton", "AXComboBox"}
DROPDOWN_LISTS = {"AXList", "AXOutline", "AXTable"}  # an open combo box's list on Windows and GTK


def annotate(nodes: Dict[Hashable, Dict[str, Any]], order: Sequence[Hashable]) -> List[Dict[str, Any]]:
    """Candidates in walk order: dicts with key, role, label, tier, layer, dialog (text), menubar_item,
    in_menu, needs_label (dropped when still unlabeled), value_role."""
    info: Dict[Hashable, Dict[str, Any]] = {}
    dialogs: List[Dict[str, Any]] = []
    cands: List[Dict[str, Any]] = []

    def label_from_children(key) -> str:
        level = list(nodes[key].get("children") or [])[:4]
        reads = 0
        for _ in range(2):
            nxt = []
            for c in level:
                n = nodes.get(c)
                if n is None or reads >= 6:
                    continue
                reads += 1
                text = clean(n.get("name") or n.get("value") or n.get("desc") or "")
                if text and is_meaningful(text):
                    return text
                nxt.extend(list(n.get("children") or [])[:3])
            level = nxt
            if not level:
                break
        return ""

    for key in order:
        n = nodes[key]
        parent = n.get("parent")
        pi = info.get(parent, {}) if parent is not None else {}
        ax = n.get("ax") or "AXGroup"
        parent_ax = nodes[parent]["ax"] if parent is not None and parent in nodes else None
        if ax in ("AXMenu", "AXMenuItem") and parent_ax == "AXMenuBar":
            ax = "AXMenuBarItem"
        own_label = clean(n.get("name") or "") or clean(n.get("desc") or "")
        me: Dict[str, Any] = {
            "layer": pi.get("layer"), "dialog": pi.get("dialog"), "in_menu": pi.get("in_menu", False),
            "in_menubar": pi.get("in_menubar", False) or ax == "AXMenuBar",
            "parent_label": pi.get("parent_label", ""), "owner": None, "distance": 0,
        }
        if pi.get("owner") is not None and pi.get("distance", 0) < MAX_LABEL_OWNER_DISTANCE:
            me["owner"] = pi["owner"]
            me["distance"] = pi["distance"] + 1
        own_layer = layer_of(ax) if ax != "AXMenuBarItem" else None
        if own_layer is not None:
            me["layer"] = own_layer
            if own_layer == "menu":
                me["in_menu"] = True
            else:
                dialogs.append({"title": own_label or None, "texts": []})
                me["dialog"] = len(dialogs) - 1
        info[key] = me
        # Like the macOS reader, a control's insides are not listed (they only lend it a label); controls that
        # open menus still show the open menu.
        sealed = pi.get("sealed")
        if sealed == "all" or (sealed == "menus" and own_layer is None and ax not in DROPDOWN_LISTS):
            me["sealed"] = "all"
            continue
        if ax in INTERACTIVE and ax not in ("AXMenuItem", "AXMenuBarItem"):  # open menus list their items
            me["sealed"] = "menus" if ax in MENU_OPENERS else "all"
        if n.get("depth", 0) == 0 or not n.get("showing", True):
            me["parent_label"] = own_label or me["parent_label"]
            continue
        owner = me["owner"]

        def add(role, label, tier, needs_label=False):
            cands.append({"key": key, "role": role, "label": label, "tier": tier, "layer": me["layer"],
                          "dialog_index": me["dialog"], "menubar_item": role == "AXMenuBarItem",
                          "in_menu": me["in_menu"] and role != "AXMenuBarItem", "needs_label": needs_label,
                          "value_role": role in VALUE_ROLES})
            return len(cands) - 1

        if ax == "AXStaticText":
            text = clean(n.get("name") or n.get("value") or n.get("desc") or "")
            if text and is_meaningful(text):
                d = me["dialog"]
                if d is not None and len(dialogs[d]["texts"]) < MAX_DIALOG_TEXTS:
                    dialogs[d]["texts"].append(text)
                if owner is not None and not cands[owner]["label"]:
                    cands[owner]["label"] = text
                elif not (is_duplicate(text, me["parent_label"]) or (
                        owner is not None and is_duplicate(text, cands[owner]["label"]))):
                    add("AXStaticText", text, TIER_TEXT)
        elif ax in INTERACTIVE:
            if ax in ("AXMenuItem", "AXMenuBarItem") and not own_label and not n.get("children"):
                pass  # separator
            elif ax == "AXTextField" and not n.get("focused") and owner is not None and not cands[owner]["label"] \
                    and is_meaningful(clean(n.get("value") or "")):
                cands[owner]["label"] = clean(n.get("value") or "")
            else:
                label = own_label
                if not label and ax in CHILD_LABEL:
                    label = label_from_children(key)
                add(ax, label, TIER_INTERACTIVE)
        elif ax in ("AXRow", "AXHeading"):
            idx = add(ax, own_label, TIER_STRUCTURE, needs_label=not own_label)
            if not own_label:
                me["owner"] = idx
                me["distance"] = 0
        elif ax == "AXCell":
            text = own_label or clean(n.get("value") or "")
            if text and is_meaningful(text):
                if owner is not None and not cands[owner]["label"]:
                    cands[owner]["label"] = text
                elif not (is_duplicate(text, me["parent_label"]) or (
                        owner is not None and is_duplicate(text, cands[owner]["label"]))):
                    add("AXCell", text, TIER_STRUCTURE)
        elif ax == "AXImage":
            if own_label and is_meaningful(own_label) and not is_duplicate(own_label, me["parent_label"]):
                add("AXImage", own_label, TIER_STRUCTURE)
        elif ax == "AXGroup" and n.get("focusable") and own_label and n.get("clickable"):
            add("AXButton", own_label, TIER_INTERACTIVE)
        me["parent_label"] = own_label or me["parent_label"]

    texts: Dict[int, Optional[str]] = {}
    out = []
    for c in cands:
        if c["needs_label"] and not c["label"]:
            continue
        d = c.pop("dialog_index")
        if d is not None:
            if d not in texts:
                texts[d] = dialog_text(dialogs[d]["title"], dialogs[d]["texts"])
            c["dialog"] = texts[d]
        else:
            c["dialog"] = None
        out.append(c)
    return out
