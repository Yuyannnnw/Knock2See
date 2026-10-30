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
    if command not in ("move", "stop", "gripper", "reset", "pause", "resume", "camera"):
        raise ValueError("Unknown command")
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

    def __init__(self, seed=7, size=640, fps=10):
        self.seed, self.size, self.fps = seed, size, fps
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
            if kind == "move":
                self.action = list(data["action"])
                self.deadline = time.monotonic() + 0.3
            elif kind in ("stop", "pause", "resume", "reset"):
                self.action = [0.0] * 6
                self.deadline = 0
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
            env = make_env(camera_obs=False, offscreen_render=True, seed=self.seed)
            env.ignore_done = True
            obs = env.reset(seed=self.seed)
            last_render = 0
            frame_id = 0
            while not self.shutdown.is_set():
                started = time.monotonic()
                with self.lock:
                    reset = self.reset_requested
                    self.reset_requested = False
                    paused, camera, gripper = self.paused, self.camera, self.gripper
                    action = self.action[:] if started < self.deadline else [0.0] * 6
                if reset:
                    obs = env.reset(seed=self.seed)
                elif not paused:
                    obs, _, _, _ = env.step(np.array(action + [gripper]))
                if not np.isfinite(env.sim.data.qpos).all():
                    raise RuntimeError("Simulation became non-finite; restart the server")
                if started - last_render >= 1 / self.fps:
                    # Direct MuJoCo render returns bottom-up pixels.
                    pixels = env.sim.render(width=self.size, height=self.size,
                                            camera_name=camera)[::-1]
                    output = io.BytesIO()
                    Image.fromarray(pixels).save(output, format="JPEG", quality=85)
                    frame_id += 1
                    with self.lock:
                        self.frame = output.getvalue()
                        self.state = {
                            "status": "paused" if paused else "running", "camera": camera,
                            "frame_id": frame_id, "sim_time": float(env.sim.data.time),
                            "eef_position": obs["robot0_eef_pos"].tolist(),
                            "joint_positions": env.sim.data.qpos[env.robots[0]._ref_joint_pos_indexes].tolist(),
                            "gripper": "open" if gripper == -1 else "closed",
                            "seed": self.seed,
                        }
                    last_render = started
                self.shutdown.wait(max(0, 1 / env.control_freq - (time.monotonic() - started)))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--gl", choices=["egl", "osmesa"], default="egl")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 64 <= args.size <= 1024 or not 1 <= args.fps <= 30:
        parser.error("port: 1–65535; size: 64–1024; fps: 1–30")
    os.environ["MUJOCO_GL"] = args.gl
    sim = Simulation(args.seed, args.size, args.fps)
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
