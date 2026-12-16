// Waterfall Helper: exposes window geometry and focus to the Waterfall assistant on the session bus.
// GNOME on Wayland gives ordinary apps no way to learn where windows are; accessibility reports
// coordinates relative to each window, so Waterfall adds the window's position from here.
import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import Meta from 'gi://Meta';
import Shell from 'gi://Shell';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';

const IFACE = `
<node>
  <interface name="org.waterfall.Helper">
    <method name="GetFocusedWindow"><arg type="s" direction="out" name="json"/></method>
    <method name="ListWindows"><arg type="s" direction="out" name="json"/></method>
    <method name="ActivateWindow"><arg type="t" direction="in" name="id"/><arg type="b" direction="out" name="ok"/></method>
    <method name="GetPointer"><arg type="i" direction="out" name="x"/><arg type="i" direction="out" name="y"/></method>
    <method name="GetWorkArea"><arg type="s" direction="out" name="json"/></method>
    <method name="Version"><arg type="u" direction="out" name="version"/></method>
  </interface>
</node>`;

function rect(r) {
    return {x: r.x, y: r.y, width: r.width, height: r.height};
}

function describe(win) {
    if (!win)
        return null;
    let app = null;
    try {
        app = Shell.WindowTracker.get_default().get_window_app(win);
    } catch (e) {
        app = null;
    }
    let appId = app ? app.get_id() : null;
    return {
        id: Number(win.get_id()),
        pid: win.get_pid(),
        wm_class: win.get_wm_class(),
        wm_class_instance: win.get_wm_class_instance(),
        gtk_app_id: win.get_gtk_application_id ? win.get_gtk_application_id() : null,
        sandboxed_app_id: win.get_sandboxed_app_id ? win.get_sandboxed_app_id() : null,
        app_id: appId,
        app_name: app ? app.get_name() : null,
        title: win.get_title(),
        frame: rect(win.get_frame_rect()),
        buffer: rect(win.get_buffer_rect()),
        maximized: win.get_maximized ? win.get_maximized() : 0,
        fullscreen: win.is_fullscreen(),
        minimized: win.minimized,
        monitor: win.get_monitor(),
        client_type: win.get_client_type(),
        window_type: win.get_window_type(),
        focused: win.has_focus(),
        skip_taskbar: win.skip_taskbar,
        workspace: win.get_workspace() ? win.get_workspace().index() : -1,
    };
}

class HelperService {
    GetFocusedWindow() {
        return JSON.stringify(describe(global.display.get_focus_window()));
    }

    ListWindows() {
        const ws = global.workspace_manager.get_active_workspace();
        // Most recently used first.
        const tab = global.display.get_tab_list(Meta.TabList.NORMAL_ALL, ws);
        const seen = new Set(tab);
        const rest = global.get_window_actors().map(a => a.meta_window).filter(w => !seen.has(w));
        return JSON.stringify(tab.concat(rest).map(describe));
    }

    ActivateWindow(id) {
        const actor = global.get_window_actors().find(a => Number(a.meta_window.get_id()) === Number(id));
        if (!actor)
            return false;
        const win = actor.meta_window;
        const time = global.get_current_time();
        if (win.get_workspace())
            win.get_workspace().activate_with_focus(win, time);
        else
            win.activate(time);
        return true;
    }

    GetPointer() {
        const [x, y] = global.get_pointer();
        return [x, y];
    }

    GetWorkArea() {
        const ws = global.workspace_manager.get_active_workspace();
        const monitors = [];
        for (let i = 0; i < global.display.get_n_monitors(); i++) {
            monitors.push({
                index: i,
                geometry: rect(global.display.get_monitor_geometry(i)),
                workarea: rect(ws.get_work_area_for_monitor(i)),
                scale: global.display.get_monitor_scale(i),
                primary: i === global.display.get_primary_monitor(),
            });
        }
        return JSON.stringify({monitors});
    }

    Version() {
        return 1;
    }
}

export default class WaterfallHelper extends Extension {
    enable() {
        this._service = new HelperService();
        this._dbus = Gio.DBusExportedObject.wrapJSObject(IFACE, this._service);
        this._dbus.export(Gio.DBus.session, '/org/waterfall/Helper');
        this._owner = Gio.bus_own_name_on_connection(Gio.DBus.session, 'org.waterfall.Helper',
            Gio.BusNameOwnerFlags.REPLACE, null, null);
    }

    disable() {
        if (this._owner) {
            Gio.bus_unown_name(this._owner);
            this._owner = 0;
        }
        if (this._dbus) {
            this._dbus.unexport();
            this._dbus = null;
        }
        this._service = null;
    }
}

void GLib;
void Main;
