"""Local browser console. MuJoCo and EGL are owned by one simulation thread."""

import argparse
import io
import json
import math
import os
from pathlib import Path
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

STATIC = Path(__file__).with_name("web")
CAMERAS = ("overview", "agentview", "robot0_eye_in_hand")


def validate_command(data):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    command = data.get("command")
    if command not in ("move", "stop", "gripper", "reset", "pause", "resume", "camera", "skill", "select_cup"):
        raise ValueError("Unknown command")
    if command == "skill" and data.get("name") not in ("pick", "knock", "sort_ceramic", "sort_glass", "sort_metal", "sort_plastic"):
        raise ValueError("Unknown skill")
    if command == "select_cup" and not isinstance(data.get("cup_id"), str):
        raise ValueError("cup_id must be a string")
    if command == "move":
        action = data.get("action")
        if not isinstance(action, list) or len(action) != 6:
            raise ValueError("action must contain six numbers")
        if any(type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 0.5 for x in action):
            raise ValueError("action components must be finite and between -0.5 and 0.5")
    if command == "camera" and data.get("camera") not in CAMERAS:
        raise ValueError("Unknown camera")
    if command == "gripper" and data.get("value") not in (-1, 1):
        raise ValueError("gripper value must be -1 (open) or 1 (closed)")
    return data


class Simulation:
    """Shared snapshots and expiring commands; no HTTP thread touches MuJoCo."""

    def __init__(self, seed=7, size=640, fps=10, object_xml=None, cup_catalog=None):
        self.seed, self.size, self.fps = seed, size, fps
        self.object_xml = object_xml
        self.cup_catalog = cup_catalog or []
        self.pending_cup = None
        self.selected_cup = next((c["id"] for c in self.cup_catalog
                                  if c["path"] == object_xml), None)
        self.skill = None
        self.skill_result = None
        self.audio_result = None
        self.audio_pool = None
        self.audio_event = 0
        self.cancel_reason = None
        self.lock = threading.Lock()
        self.shutdown = threading.Event()
        self.action = [0.0] * 6
        self.deadline = 0.0
        self.gripper = -1
        self.paused = False
        self.reset_requested = False
        self.camera = "overview"
        self.frame = None
        self.state = {"status": "starting", "message": "Loading Franka and renderer…"}
        self.thread = threading.Thread(target=self.run, name="simulation", daemon=True)

    def command(self, data):
        data = validate_command(data)
        with self.lock:
            kind = data["command"]
            if self.pending_cup is not None and kind not in ("camera", "stop"):
                raise ValueError("Wait for the selected cup to finish loading")
            if kind == "select_cup":
                cup = next((c for c in self.cup_catalog if c["id"] == data["cup_id"]), None)
                if cup is None:
                    raise ValueError("Unknown cup")
                if self.skill is not None or self.reset_requested:
                    raise ValueError("Stop the current skill and wait before choosing a cup")
                if self.state.get("status") not in ("running", "paused"):
                    raise ValueError("Wait for the simulator to be ready")
                self.pending_cup = cup
                self.action = [0.0] * 6
                self.deadline = 0
                self.state = {**self.state, "status": "loading", "message": "Loading selected cup…"}
            elif kind == "skill":
                if self.state.get("status") not in ("running", "paused") or self.paused or self.reset_requested:
                    raise ValueError("Resume the simulation before starting a skill")
                if self.skill is not None:
                    raise ValueError("A skill is already running")
                self.action = [0.0] * 6
                self.deadline = 0
                self.skill = data["name"]
                if self.skill == "knock":
                    self.audio_result = None
                self.skill_result = None
                self.cancel_reason = None
            elif kind in ("move", "gripper") and self.skill is not None:
                raise ValueError("Stop the running skill before manual control")
            elif kind == "move":
                self.action = list(data["action"])
                self.deadline = time.monotonic() + 0.3
            elif kind in ("stop", "pause", "resume", "reset"):
                self.action = [0.0] * 6
                self.deadline = 0
                if self.skill is not None and kind != "resume":
                    self.cancel_reason = f"Cancelled by {kind}"
                if kind == "reset":
                    self.reset_requested = True
                    self.gripper = -1
                elif kind != "stop":
                    self.paused = kind == "pause"
            elif kind == "gripper":
                self.gripper = data["value"]
            elif kind == "camera":
                self.camera = data["camera"]

    def run(self):
        env = None
        try:
            import numpy as np
            from PIL import Image
            from . import make_env
            from .primitives import SkillRunner, SkillFailure, PrimitiveResult
            env = make_env(camera_obs=False, offscreen_render=True, seed=self.seed,
                           object_xml=self.object_xml)
            env.ignore_done = True
            env.reset(seed=self.seed)
            last_render = 0
            frame_id = 0
            runner = None

            def publish(force=False):
                nonlocal last_render, frame_id
                now = time.monotonic()
                if not force and now - last_render < 1 / self.fps:
                    return
                with self.lock:
                    camera = self.camera
                pixels = env.sim.render(width=self.size, height=self.size,
                                        camera_name=camera)[::-1]
                output = io.BytesIO()
                Image.fromarray(pixels).save(output, format="JPEG", quality=85)
                frame_id += 1
                with self.lock:
                    self.frame = output.getvalue()
                    self.state = {
                        "status": "loading" if self.pending_cup else ("paused" if self.paused else "running"),
                        "message": "Loading selected cup…" if self.pending_cup else "",
                        "camera": camera,
                        "frame_id": frame_id, "sim_time": float(env.sim.data.time),
                        "eef_position": env.sim.data.site_xpos[
                            env.sim.model.site_name2id(env.robots[0].gripper["right"].important_sites["grip_site"])
                        ].tolist(),
                        "joint_positions": env.sim.data.qpos[env.robots[0]._ref_joint_pos_indexes].tolist(),
                        "gripper": "open" if self.gripper == -1 else "closed",
                        "seed": self.seed, "skill": self.skill,
                        "skill_steps": runner.steps if self.skill and runner else 0,
                        "skill_result": self.skill_result,
                        "audio": self.audio_result,
                        "cups": [{"id": c["id"], "label": c["label"]} for c in self.cup_catalog],
                        "selected_cup": self.selected_cup,
                        "object": str(self.object_xml) if self.object_xml else "cube",
                    }
                last_render = now

            def check_cancel():
                with self.lock:
                    reason = self.cancel_reason
                if reason or self.shutdown.is_set():
                    raise SkillFailure(reason or "Cancelled by shutdown")

            def on_skill_step(env):
                started = time.monotonic()
                with self.lock:
                    self.gripper = runner.gripper
                publish()
                check_cancel()
                self.shutdown.wait(max(0, env.control_timestep - (time.monotonic() - started)))
                check_cancel()

            while not self.shutdown.is_set():
                started = time.monotonic()
                with self.lock:
                    selection = self.pending_cup
                    reset = self.reset_requested
                    paused, gripper, skill = self.paused, self.gripper, self.skill
                    action = self.action[:] if started < self.deadline else [0.0] * 6
                if selection is not None:
                    env.close()
                    env = None
                    env = make_env(camera_obs=False, offscreen_render=True, seed=self.seed,
                                   object_xml=selection["path"])
                    env.ignore_done = True
                    env.reset(seed=self.seed)
                    runner = None
                    with self.lock:
                        self.object_xml = selection["path"]
                        self.selected_cup = selection["id"]
                        self.pending_cup = None
                        self.gripper = -1
                        self.skill_result = None
                        self.audio_result = None
                        self.audio_pool = None
                    publish(force=True)
                    continue
                if reset:
                    env.reset(seed=self.seed)
                    with self.lock:
                        self.gripper = -1
                        self.reset_requested = False
                        self.audio_result = None
                        self.audio_pool = None
                    publish(force=True)
                if skill:
                    runner = SkillRunner(env, on_step=on_skill_step)
                    try:
                        check_cancel()
                        result = runner.run(skill)
                    except SkillFailure as exc:
                        result = PrimitiveResult(skill, False, str(exc), runner.steps)
                    with self.lock:
                        self.gripper = runner.gripper
                        self.skill_result = result.__dict__
                        if skill == "knock" and result.success:
                            self.audio_event += 1
                            self.audio_result = {**result.info["audio"], "event_id": self.audio_event}
                            self.audio_pool = env._audio_feedback
                        self.skill = None
                        self.cancel_reason = None
                    publish(force=True)
                elif not paused and not reset:
                    env.step(np.array(action + [gripper]))
                if not np.isfinite(env.sim.data.qpos).all():
                    raise RuntimeError("Simulation became non-finite; restart the server")
                publish()
                self.shutdown.wait(max(0, env.control_timestep - (time.monotonic() - started)))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            with self.lock:
                self.state = {"status": "error", "message": str(exc)}
        finally:
            if env is not None:
                env.close()


def handler_for(sim):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/state":
                with sim.lock:
                    body = json.dumps(sim.state).encode()
                self.send(200, body)
            elif path.startswith("/api/audio/"):
                audio_id = path.removeprefix("/api/audio/")
                with sim.lock:
                    pool, feedback = sim.audio_pool, sim.audio_result
                if pool is None or not feedback or feedback.get("audio_id") != audio_id:
                    return self.send(404, b'{"error":"Recording not available"}')
                try:
                    body = pool.playback(audio_id)
                except (OSError, ValueError, KeyError) as exc:
                    return self.send(409, json.dumps({"error": str(exc)}).encode())
                self.send(200, body, "audio/wav")
            elif path == "/api/frame":
                with sim.lock:
                    frame = sim.frame
                self.send(200 if frame else 503, frame or b"Frame not ready", "image/jpeg" if frame else "text/plain")
            elif path in ("/", "/app.js", "/style.css"):
                name, mime = {"/": ("index.html", "text/html; charset=utf-8"),
                              "/app.js": ("app.js", "text/javascript"),
                              "/style.css": ("style.css", "text/css")}[path]
                self.send(200, (STATIC / name).read_bytes(), mime)
            else:
                self.send(404, b'{"error":"Not found"}')

        def do_POST(self):
            if self.path != "/api/command":
                return self.send(404, b'{"error":"Not found"}')
            # Only same-origin JSON can operate this local console. No CORS.
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                return self.send(403, b'{"error":"Cross-origin command rejected"}')
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self.send(415, b'{"error":"Use application/json"}')
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(length))
                sim.command(data)
            except (ValueError, TypeError, UnicodeError) as exc:
                return self.send(400, json.dumps({"error": str(exc)}).encode())
            self.send(200, b'{"ok":true}')
    return Handler


from cups.catalog import cup_catalog as browser_cups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    objects = parser.add_mutually_exclusive_group()
    objects.add_argument("--object", type=Path, help="use a specific generated cup.xml")
    objects.add_argument("--cube", action="store_true", help="use the original 5 cm cube instead of a cup")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--gl", choices=["egl", "osmesa"], default="egl")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 64 <= args.size <= 1024 or not 1 <= args.fps <= 30:
        parser.error("port: 1–65535; size: 64–1024; fps: 1–30")
    os.environ["MUJOCO_GL"] = args.gl
    catalog = browser_cups()
    object_xml = args.object.resolve() if args.object is not None else (None if args.cube else catalog[0]["path"])
    if not any(c["path"] == object_xml for c in catalog):
        catalog.append({"id": "startup", "label": "Cube" if args.cube else f"Custom · {object_xml.parent.name}",
                        "path": object_xml})
    sim = Simulation(args.seed, args.size, args.fps, object_xml, catalog)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(sim))
    sim.thread.start()
    print(f"Knock2See console: http://127.0.0.1:{args.port}\nForward port {args.port} in VS Code. Ctrl+C stops the server.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        sim.shutdown.set()
        server.server_close()
        sim.thread.join(timeout=10)


if __name__ == "__main__":
    main()
