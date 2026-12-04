# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "mss>=10.1,<11",
#     "numpy>=2,<3",
#     "opencv-python-headless>=4.10,<5",
# ]
# ///
"""Serve the Slotbound controls on the Windows desktop that runs the game."""

import argparse
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Event, Lock, Thread, Timer
import traceback
import webbrowser

import cv2
import numpy as np

from slotbound_stop import LiveStatus, RunStopped, SYMBOLS, load_reader, run_live


HERE = Path(__file__).resolve().parent
CHOSEN_TARGETS = ("any", *SYMBOLS)
TERMINAL_PHASES = {"complete", "stopped", "error"}


class Assistant:
    def __init__(self, reader):
        self.reader = reader
        self.lock = Lock()
        self.cancelled = Event()
        self.worker = None
        self.selection = "any"
        self.status = LiveStatus("idle", None)
        self.message = ""

    def start(self, selection):
        with self.lock:
            if self.worker is not None:
                return False
            self.cancelled.clear()
            self.selection = selection
            target = None if selection == "any" else selection
            self.status = LiveStatus("starting", target)
            self.message = ""
            self.worker = Thread(target=self.run, args=(target,), daemon=True)
            self.worker.start()
            return True

    def report(self, status):
        with self.lock:
            self.status = status

    def run(self, target):
        try:
            run_live(self.reader, target, on_status=self.report, stop_requested=self.cancelled.is_set)
        except RunStopped as error:
            self.fail(str(error))
        except Exception:
            traceback.print_exc()
            self.fail("读取游戏窗口时发生错误。请确认 Slotbound 窗口已打开并重试。")
        finally:
            with self.lock:
                self.worker = None

    def fail(self, message):
        with self.lock:
            self.status = replace(self.status, phase="error")
            self.message = message

    def stop(self):
        with self.lock:
            if self.worker is not None:
                self.cancelled.set()

    def snapshot(self):
        with self.lock:
            status = asdict(self.status)
            busy = self.worker is not None
            if busy and self.cancelled.is_set() and status["phase"] not in TERMINAL_PHASES:
                status["phase"] = "stopping"
            return dict(status, busy=busy, selection=self.selection, message=self.message)


def symbol_assets(reader):
    assets = {}
    for name, (image, _) in reader.templates.items():
        background = np.median(image[:, [0, -1]], axis=(0, 1))
        foreground = np.linalg.norm(image.astype(np.float32) - background, axis=2) > 48
        sprite = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        sprite[:, :, 3] = foreground.astype(np.uint8) * 255
        ok, encoded = cv2.imencode(".png", sprite)
        if not ok:
            raise RuntimeError(f"Could not encode {name}")
        assets[f"/symbols/{name}.png"] = encoded.tobytes()
    return assets


class ControlsServer(ThreadingHTTPServer):
    def __init__(self, address, reader):
        super().__init__(address, ControlsHandler)
        self.host = f"{self.server_address[0]}:{self.server_port}"
        self.origin = f"http://{self.host}"
        self.assistant = Assistant(reader)
        self.symbols = symbol_assets(reader)


class ControlsHandler(BaseHTTPRequestHandler):
    def reply(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, payload):
        self.reply(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def local_host(self):
        return self.headers.get("Host") == self.server.host

    def do_GET(self):
        if not self.local_host():
            self.send_json(403, {"error": "请在本机打开助手页面。"})
        elif self.path == "/":
            self.reply(200, (HERE / "slotbound_page.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self.send_json(200, self.server.assistant.snapshot())
        elif self.path in self.server.symbols:
            self.reply(200, self.server.symbols[self.path], "image/png")
        elif self.path == "/favicon.ico":
            self.reply(204, b"", "image/x-icon")
        else:
            self.send_json(404, {"error": "页面不存在。"})

    def do_POST(self):
        if not self.local_host() or self.headers.get("Origin") != self.server.origin:
            self.send_json(403, {"error": "请从本机助手页面操作。"})
            return
        if self.path not in ("/api/start", "/api/stop"):
            self.send_json(404, {"error": "操作不存在。"})
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 512 or self.headers.get_content_type() != "application/json":
                raise ValueError("Invalid request body")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("Expected an object")
        except (ValueError, UnicodeError):
            self.send_json(400, {"error": "无法读取操作参数。"})
            return
        assistant = self.server.assistant
        if self.path == "/api/start":
            target = body.get("target")
            if target not in CHOSEN_TARGETS:
                self.send_json(400, {"error": "请选择一个图标。"})
                return
            if not assistant.start(target):
                self.send_json(409, {"error": "已有一轮监听正在运行。"})
                return
        else:
            assistant.stop()
        self.send_json(200, assistant.snapshot())

    def log_message(self, format, *args):
        """Keep polling requests out of the launcher console."""


def main():
    parser = argparse.ArgumentParser(description="启动 Slotbound 本机控制页")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        reader = load_reader()
        with ControlsServer(("127.0.0.1", args.port), reader) as server:
            print(f"Slotbound 助手已启动 {server.origin}/", flush=True)
            if not args.no_browser:
                Timer(0.2, webbrowser.open, args=(server.origin + "/",)).start()
            try:
                server.serve_forever()
            finally:
                server.assistant.stop()
    except KeyboardInterrupt:
        return 130
    except (OSError, RunStopped) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
