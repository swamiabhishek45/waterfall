"""Unit tests for the platform-independent core: the action parser, launcher resolution, risk checks,
instant commands and accessibility-tree labeling."""
from waterfall.core import launch, risk, tree
from waterfall.core.actions import (ClearAnnotations, Click, ElementTarget, Key, KeyModifier, Look, MouseButton,
                                    Open, PointTarget, Scroll, Set, Type, Wait)
from waterfall.core.instant import instant_actions
from waterfall.core.parser import Invalid, ParsedAction, Prose, StreamingActionParser, parse_line


def act(line):
    r = parse_line(line)
    assert isinstance(r, ParsedAction), r
    return r.action


# MARK: Parser

def test_click_variants():
    assert act("click #12") == Click(ElementTarget(12), MouseButton.LEFT, 1, ())
    assert act("double-click 640,412").target == PointTarget(640.0, 412.0)
    assert act("double-click 640,412").count == 2
    assert act("right-click #3").button == MouseButton.RIGHT
    assert act("- click #2").target == ElementTarget(2)  # list markers are tolerated


def test_type_and_set():
    assert act('type "hello world"') == Type("hello world")
    assert act('set #7 "abc"') == Set(ElementTarget(7), "abc")


def test_keys_map_cmd_to_ctrl_and_repeat():
    k = act("key cmd+shift+t")
    assert isinstance(k, Key)
    assert k.combos[0].key == "t"
    assert set(k.combos[0].modifiers) == {KeyModifier.CTRL, KeyModifier.SHIFT}
    assert act("key tab*3").combos[0].repeat == 3
    assert act("press enter").combos[0].key == "return"


def test_scroll_open_wait_look():
    assert act("scroll down 5") == Scroll(None, 0, 5)
    assert act("scroll #4 up").dy < 0
    assert act("open Firefox") == Open("Firefox")
    assert act("wait 500") == Wait(500)
    assert act("wait 2s") == Wait(2000)
    assert act("look") == Look(False)
    assert act("look screenshot") == Look(True)
    assert isinstance(act("clear"), ClearAnnotations)


def test_annotation_with_label_and_color():
    a = act('circle #4 "here" red').annotation
    assert a.target == ElementTarget(4) and a.label == "here" and a.color == "red"


def test_noise_lines():
    assert parse_line("") is None
    assert parse_line("```") is None
    assert parse_line("// comment") is None
    assert isinstance(parse_line("I think I should click the button"), Prose)
    assert isinstance(parse_line("frobnicate #3"), Prose)  # same as the original: a word and a space read as prose
    assert isinstance(parse_line("frobnicate"), Invalid)


def test_streaming_parser_splits_lines_as_they_complete():
    p = StreamingActionParser()
    first = p.feed('click #1\ntype "a')
    assert [r.action for r in first] == [Click(ElementTarget(1), MouseButton.LEFT, 1, ())]
    assert [r.action for r in p.feed('bc"\nkey ret')] == [Type("abc")]
    assert p.finish()[0].action.combos[0].key == "return"


# MARK: Launch

def test_web_urls():
    assert launch.web_url("youtube.com") == "https://youtube.com"
    assert launch.web_url("firefox") is None
    assert launch.explicit_url("https://a.b/c")[0] == "https://a.b/c"


def test_resolve_apps_and_suggestions():
    apps = [launch.AppEntry("Calculator", ["calculator"], None), launch.AppEntry("Firefox", ["firefox"], None)]
    assert launch.resolve("firefox", apps).kind == "app"
    miss = launch.resolve("calculater", apps)
    assert miss.kind == "notfound" and miss.suggestions == ["Calculator"]
    assert launch.resolve("zzqq", apps).suggestions == []


# MARK: Risk

def test_dangerous_shell_text():
    assert risk.dangerous_shell_text("rm -rf / --no-preserve-root")
    assert risk.dangerous_shell_text("ls -la") is None


def test_trash_labels():
    assert risk.is_trash("Move to Trash")
    assert not risk.is_trash("Open")


def test_live_checked_keys():
    # Return and Space get the live default-button / focused-control check; shortcuts do not.
    assert risk.is_guarded_key(act("key return").combos[0])
    assert risk.is_guarded_key(act("key space").combos[0])
    assert not risk.is_guarded_key(act("key ctrl+c").combos[0])


# MARK: Instant commands

def test_instant_commands():
    assert instant_actions("open firefox") == [Open("firefox")]
    assert instant_actions("scroll down") == [Scroll(None, 0, 5)]
    tab = instant_actions("new tab", frontmost_id="google-chrome")
    assert tab and tab[0].combos[0].key == "t"
    assert instant_actions("write me an essay") is None


# MARK: Tree labeling

def _node(ax, name="", parent=None, children=(), **kw):
    n = {"ax": ax, "name": name, "parent": parent, "children": list(children), "showing": True, "depth": 0,
         "desc": "", "value": None, "focusable": False, "clickable": False, "focused": False}
    n.update(kw)
    return n


def test_button_takes_label_from_child_text():
    nodes = {
        "win": _node("AXWindow", "App", children=["btn"]),
        "btn": _node("AXButton", "", parent="win", children=["txt"], depth=1),
        "txt": _node("AXStaticText", "Save", parent="btn", depth=2),
    }
    cands = tree.annotate(nodes, ["win", "btn", "txt"])
    btn = next(c for c in cands if c["key"] == "btn")
    assert btn["label"] == "Save" and btn["role"] == "AXButton" and btn["tier"] == 0
    # The child text only repeats the button's label: it is not listed again.
    assert all(c["key"] != "txt" for c in cands)


def test_menu_items_are_layered():
    nodes = {
        "menu": _node("AXMenu", "", children=["i1"]),
        "i1": _node("AXMenuItem", "Copy", parent="menu", depth=1),
    }
    cands = tree.annotate(nodes, ["menu", "i1"])
    item = next(c for c in cands if c["key"] == "i1")
    assert item["in_menu"] and item["layer"] == "menu"


def test_text_field_contents_are_not_listed_twice():
    nodes = {
        "win": _node("AXWindow", "App", children=["f"]),
        "f": _node("AXTextField", "Search", parent="win", children=["t"], depth=1, value="cats"),
        "t": _node("AXStaticText", "cats", parent="f", depth=2),
    }
    cands = tree.annotate(nodes, ["win", "f", "t"])
    assert [c["key"] for c in cands] == ["f"]


def test_combo_box_shows_its_open_list():
    nodes = {
        "win": _node("AXWindow", "App", children=["cb"]),
        "cb": _node("AXComboBox", "Size", parent="win", children=["list"], depth=1),
        "list": _node("AXList", "", parent="cb", children=["opt"], depth=2),
        "opt": _node("AXMenuItem", "Large", parent="list", depth=3),
    }
    cands = tree.annotate(nodes, ["win", "cb", "list", "opt"])
    assert "opt" in [c["key"] for c in cands]
