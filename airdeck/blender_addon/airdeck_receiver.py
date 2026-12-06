"""Blender Add-on: AirDeck 3D Gesture Receiver.

Install in Blender: Edit -> Preferences -> Add-ons -> Install... -> select this file.
Open the 3D Viewport Sidebar (N) -> 'AirDeck' tab to enable/configure.
"""

bl_info = {
    "name": "AirDeck Gesture Receiver",
    "author": "AirDeck",
    "version": (1, 0, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar > AirDeck",
    "description": "Receives real-time 3D gesture deltas from AirDeck over UDP.",
    "category": "3D View",
}

import json
import math
import socket
import time

import bpy
from mathutils import Euler, Quaternion, Vector


class _ReceiverState:
    sock = None
    running = False
    port = 9450
    last_packet_time = 0.0
    last_ack_time = 0.0
    last_axis = "FREE"
    last_mode = "IDLE"
    packet_count = 0


_STATE = _ReceiverState()


def _apply_axis_mask(vec: Vector, axis: str) -> Vector:
    if axis == "X":
        return Vector((vec.x, 0.0, 0.0))
    if axis == "Y":
        return Vector((0.0, vec.y, 0.0))
    if axis == "Z":
        return Vector((0.0, 0.0, vec.z))
    return vec


def _find_view3d_region():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        return area, space.region_3d
    return None, None


def _process_packet(pkt: dict, props, area, rv3d) -> bool:
    dx = float(pkt.get("dx", 0.0)) * props.sensitivity
    dy = float(pkt.get("dy", 0.0)) * props.sensitivity
    dz = float(pkt.get("dz", 0.0)) * props.sensitivity
    rx = float(pkt.get("rx", 0.0)) * props.sensitivity
    ry = float(pkt.get("ry", 0.0)) * props.sensitivity
    rz = float(pkt.get("rz", 0.0)) * props.sensitivity
    scale = float(pkt.get("scale", 1.0))
    mode = str(pkt.get("mode", "translate"))
    axis = str(pkt.get("axis", "FREE"))

    _STATE.last_axis = axis
    _STATE.last_mode = mode.upper()
    _STATE.last_packet_time = time.monotonic()
    _STATE.packet_count += 1

    if mode == "reset_view" and rv3d is not None:
        rv3d.view_location = Vector((0.0, 0.0, 0.0))
        rv3d.view_distance = 10.0
        return True

    if mode == "zoom" and rv3d is not None:
        rv3d.view_distance = max(0.2, min(500.0, rv3d.view_distance * max(0.5, 1.0 - dz * 0.25)))
        return True

    if mode == "orbit" and rv3d is not None:
        # Unified smooth orbit sensitivity across single-hand fist and two-hand anchor orbit
        yaw_delta = -ry * 1.1 - dx * 3.0
        pitch_delta = -rx * 1.1 - dy * 3.0
        yaw = Quaternion(Vector((0.0, 0.0, 1.0)), yaw_delta)
        right_vec = rv3d.view_rotation @ Vector((1.0, 0.0, 0.0))
        pitch = Quaternion(right_vec, pitch_delta)
        rv3d.view_rotation = (yaw @ pitch @ rv3d.view_rotation).normalized()
        return True

    obj = bpy.context.active_object if props.target_mode == "OBJECT" else None

    if obj is not None:
        if mode in ("translate", "transform"):
            if axis == "FREE" and rv3d is not None:
                # View-aligned screen-space translation feels natural from any camera angle
                delta_world = rv3d.view_rotation @ Vector((dx * 8.0, -dy * 8.0, -dz * 8.0))
            else:
                delta_world = _apply_axis_mask(Vector((dx * 8.0, dz * 8.0, -dy * 8.0)), axis)
            obj.location += delta_world

        if mode == "transform":
            if abs(scale - 1.0) > 1e-4:
                s_delta = max(0.5, min(1.5, 1.0 + (scale - 1.0) * props.sensitivity))
                s_vec = Vector((s_delta, s_delta, s_delta))
                if axis == "X":
                    s_vec = Vector((s_delta, 1.0, 1.0))
                elif axis == "Y":
                    s_vec = Vector((1.0, s_delta, 1.0))
                elif axis == "Z":
                    s_vec = Vector((1.0, 1.0, s_delta))
                obj.scale = Vector((
                    max(0.01, obj.scale.x * s_vec.x),
                    max(0.01, obj.scale.y * s_vec.y),
                    max(0.01, obj.scale.z * s_vec.z),
                ))

            if abs(rz) > 1e-4:
                rot_axis = axis if axis in ("X", "Y", "Z") else "Z"
                eul = Euler((
                    rz if rot_axis == "X" else 0.0,
                    rz if rot_axis == "Y" else 0.0,
                    rz if rot_axis == "Z" else 0.0,
                ), "XYZ")
                obj.rotation_euler.rotate(eul)
        return True

    elif rv3d is not None:
        pan_vec = rv3d.view_rotation @ Vector((-dx * rv3d.view_distance, dy * rv3d.view_distance, 0.0))
        rv3d.view_location += pan_vec
        if abs(scale - 1.0) > 1e-4:
            rv3d.view_distance = max(0.2, min(500.0, rv3d.view_distance / max(0.5, scale)))
        if abs(rz) > 1e-4:
            fwd = rv3d.view_rotation @ Vector((0.0, 0.0, 1.0))
            rv3d.view_rotation = (Quaternion(fwd, rz) @ rv3d.view_rotation).normalized()
        return True

    return False


def _airdeck_timer_callback():
    if not _STATE.running or _STATE.sock is None:
        return None

    scene = bpy.context.scene
    props = getattr(scene, "airdeck_props", None)
    if props is None:
        return 0.02

    latest_packets = []
    last_addr = None
    for _ in range(32):
        try:
            data, addr = _STATE.sock.recvfrom(4096)
            last_addr = addr
            for line in data.decode("utf-8", errors="ignore").splitlines():
                if line.strip():
                    latest_packets.append(json.loads(line))
        except BlockingIOError:
            break
        except Exception:
            break

    if last_addr is not None:
        now = time.monotonic()
        if now - _STATE.last_ack_time >= 0.4:
            _STATE.last_ack_time = now
            try:
                _STATE.sock.sendto(b"ACK\n", last_addr)
            except Exception:
                pass

    if latest_packets:
        area, rv3d = _find_view3d_region()
        needs_redraw = False
        for pkt in latest_packets:
            if _process_packet(pkt, props, area, rv3d):
                needs_redraw = True
        if needs_redraw and area is not None:
            area.tag_redraw()

    return 0.016  # ~60 Hz non-blocking poll


class AirDeckProperties(bpy.types.PropertyGroup):
    port: bpy.props.IntProperty(name="UDP Port", default=9450, min=1024, max=65535)
    sensitivity: bpy.props.FloatProperty(name="Sensitivity", default=1.0, min=0.1, max=5.0)
    target_mode: bpy.props.EnumProperty(
        name="Target",
        items=[
            ("OBJECT", "Selected Object", "Transform active object"),
            ("VIEWPORT", "3D Viewport", "Pan, zoom, and orbit viewport"),
        ],
        default="OBJECT",
    )


class AIRDECK_OT_toggle(bpy.types.Operator):
    bl_idname = "airdeck.toggle_receiver"
    bl_label = "Toggle AirDeck Receiver"
    bl_description = "Start or stop listening for AirDeck UDP gesture packets"

    def execute(self, context):
        props = context.scene.airdeck_props
        if _STATE.running:
            _STATE.running = False
            if _STATE.sock:
                try:
                    _STATE.sock.close()
                except Exception:
                    pass
                _STATE.sock = None
            self.report({"INFO"}, "AirDeck receiver stopped.")
        else:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.bind(("127.0.0.1", props.port))
                sock.setblocking(False)
                _STATE.sock = sock
                _STATE.port = props.port
                _STATE.running = True
                _STATE.packet_count = 0
                bpy.app.timers.register(_airdeck_timer_callback, first_interval=0.016)
                self.report({"INFO"}, f"AirDeck listening on UDP 127.0.0.1:{props.port}")
            except Exception as exc:
                self.report({"ERROR"}, f"Failed to bind UDP port {props.port}: {exc}")
                return {"CANCELLED"}
        return {"FINISHED"}


class AIRDECK_PT_panel(bpy.types.Panel):
    bl_label = "AirDeck HUD Link"
    bl_idname = "AIRDECK_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AirDeck"

    def draw(self, context):
        layout = self.layout
        props = context.scene.airdeck_props

        row = layout.row()
        row.scale_y = 1.4
        label = "STOP RECEIVER" if _STATE.running else "START RECEIVER"
        icon = "PAUSE" if _STATE.running else "PLAY"
        row.operator("airdeck.toggle_receiver", text=label, icon=icon)

        box = layout.box()
        if _STATE.running:
            connected = (time.monotonic() - _STATE.last_packet_time) < 1.5
            status = "CONNECTED (ACTIVE)" if connected else f"LISTENING :{ _STATE.port }"
            box.label(text=f"Status: {status}", icon="LINKED" if connected else "RADIOBUT_ON")
            box.label(text=f"Mode: {_STATE.last_mode} | Axis: {_STATE.last_axis}")
            box.label(text=f"Packets: {_STATE.packet_count}")
        else:
            box.label(text="Status: OFFLINE", icon="UNLINKED")

        layout.prop(props, "target_mode")
        layout.prop(props, "sensitivity")
        layout.prop(props, "port")


_CLASSES = (AirDeckProperties, AIRDECK_OT_toggle, AIRDECK_PT_panel)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.airdeck_props = bpy.props.PointerProperty(type=AirDeckProperties)


def unregister():
    if _STATE.running:
        _STATE.running = False
        if _STATE.sock:
            try:
                _STATE.sock.close()
            except Exception:
                pass
            _STATE.sock = None
    del bpy.types.Scene.airdeck_props
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
