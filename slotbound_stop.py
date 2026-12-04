# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "mss>=10.1,<11",
#     "numpy>=2,<3",
#     "opencv-python-headless>=4.10,<5",
# ]
# ///
"""Find the same three icons on Slotbound's three manual-stop reels."""

import argparse
import ctypes as ct
from ctypes import wintypes as win
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import cv2
from mss import MSS
import numpy as np


SYMBOLS = {
    "crown": "王冠",
    "shield": "盾牌",
    "bow": "弓箭",
    "mage_hat": "法师帽",
    "spear": "长枪",
    "horse": "马",
    "jester_hat": "小丑帽",
}
JOKER = "jester_hat"

# Positions at the game's 1280 × 720 client resolution.
CLIENT_SIZE = (1280, 720)
PANEL_X, PANEL_Y, PANEL_W, PANEL_H = 50, 191, 261, 316
COLUMN_CENTERS = (46, 133, 220)
FIRST_ROW_CENTER = 53
ROW_SPACING = 88
STOP_CENTER_Y = 287
MOVING_SHIFTS = range(-30, -14)
SETTLED_SHIFTS = range(-3, 4)
MAX_COLOR_ERROR = 37.0
CLICK_FRAME_MAX_AGE = 0.018
STOP_SETTLE_SECONDS = 0.08
STOP_VERIFY_SECONDS = 1.5
DEFAULT_TIMEOUT = 300
TEMPLATE_FILE = Path(__file__).with_name("slotbound_symbols.npz")


def red_stop_fraction(panel, x):
    blue, green, red = panel[270:304, x - 28:x + 28].astype(np.int16).transpose(2, 0, 1)
    red_pixels = (red > 103) & (red - green > 35) & (red - blue > 20)
    return np.mean(red_pixels)


@dataclass(frozen=True)
class Match:
    symbol: str | None
    error: float
    shift: int
    symbols: tuple[str, str, str]

    def description(self):
        if self.symbols[0] == self.symbols[1] == self.symbols[2]:
            return f"三个{SYMBOLS[self.symbols[0]]}"
        return "、".join(SYMBOLS[symbol] for symbol in self.symbols)


class ReelReader:
    def __init__(self, template_file):
        with np.load(template_file, allow_pickle=False) as samples:
            self.stop_label = samples["stop_label"]
            self.templates = {}
            for name in SYMBOLS:
                image = samples[name]
                mask = samples[f"{name}_mask"]
                self.templates[name] = (image, mask)

    def stop_buttons(self, panel):
        active = []
        for x in COLUMN_CENTERS:
            if red_stop_fraction(panel, x) < 0.42:
                active.append(False)
                continue
            text_region = cv2.cvtColor(panel[264:309, x - 31:x + 31], cv2.COLOR_BGR2GRAY)
            score = cv2.matchTemplate(text_region, self.stop_label, cv2.TM_CCOEFF_NORMED).max()
            active.append(score >= 0.72)
        return tuple(active)

    @staticmethod
    def row_errors(strip, center, template, mask, shifts, *, trim_top=0):
        half = template.shape[0] // 2
        band = strip[center - half + shifts.start + trim_top - 1:center + half + shifts.stop]
        visible_mask = mask[trim_top:]
        distances = cv2.matchTemplate(
            band, template[trim_top:], cv2.TM_SQDIFF, mask=visible_mask
        ).min(axis=1)
        # Neighboring positions cover one pixel of rounding after resampling.
        return np.minimum.reduce((distances[:-2], distances[1:-1], distances[2:])) / (3 * np.count_nonzero(visible_mask))

    def match(self, panel, column, target=None, *, moving=True):
        x = COLUMN_CENTERS[column]
        strip = panel[:282, x - 39:x + 39]
        shifts = MOVING_SHIFTS if moving else SETTLED_SHIFTS
        cached = {}

        def scores(row, name):
            key = (row, name)
            if key not in cached:
                template, mask = self.templates[name]
                center = FIRST_ROW_CENTER + row * ROW_SPACING
                # The top symbol is still entering the reel before the next alignment.
                trim_top = 24 if moving and row == 0 else 0
                cached[key] = self.row_errors(strip, center, template, mask, shifts, trim_top=trim_top)
            return cached[key]

        def compatible_errors(row, name):
            return np.minimum(scores(row, name), scores(row, JOKER))

        candidates = (target,) if target else SYMBOLS
        best = None
        for name in candidates:
            worst_error = compatible_errors(1, name)
            if worst_error.min() > MAX_COLOR_ERROR**2:
                continue
            for row in (2, 0):
                worst_error = np.maximum(worst_error, compatible_errors(row, name))
                if worst_error.min() > MAX_COLOR_ERROR**2:
                    break
            else:
                best_shift = int(np.argmin(worst_error))
                error = float(np.sqrt(max(0, worst_error[best_shift])))
                if best is None or error < best.error:
                    symbols = tuple(
                        JOKER if scores(row, JOKER)[best_shift] < scores(row, name)[best_shift] else name
                        for row in range(3)
                    )
                    # An all-joker column leaves the automatic target open.
                    resolved = target or next((symbol for symbol in symbols if symbol != JOKER), None)
                    best = Match(resolved, error, shifts[best_shift], symbols)
                    if resolved is None:
                        return best
        return best


class RunStopped(RuntimeError):
    """The spin can no longer be verified as the requested result."""


def load_reader():
    if not TEMPLATE_FILE.is_file():
        raise RunStopped("请先运行校准工具生成 slotbound_symbols.npz。使用方法见 README。")
    return ReelReader(TEMPLATE_FILE)


class Spin:
    def __init__(self, reader, target):
        self.reader = reader
        self.target = target
        self.seen_stop = False
        self.confirmed = {}
        self.inactive_since = {}
        self.pending = None

    def confirm(self, column, match):
        if self.target is None:
            self.target = match.symbol
        self.confirmed[column] = match.symbols
        print(f"第 {column + 1} 列已确认 {match.description()}。", flush=True)

    def choose(self, panel, now):
        active = self.reader.stop_buttons(panel)
        self.seen_stop = self.seen_stop or any(active)
        if not self.seen_stop:
            return None

        if self.pending is not None:
            column, clicked_at = self.pending
            if not active[column] and now - clicked_at >= STOP_SETTLE_SECONDS:
                match = self.reader.match(panel, column, self.target, moving=False)
                if match is not None:
                    self.confirm(column, match)
                    self.pending = None
            if self.pending is not None:
                if now - clicked_at >= STOP_VERIFY_SECONDS:
                    raise RunStopped(f"第 {column + 1} 列停转后无法确认三格符合目标。")
                return None

        for column, is_active in enumerate(active):
            if is_active:
                self.inactive_since.pop(column, None)
                if column in self.confirmed:
                    raise RunStopped("转轴已经进入新一轮，请重新启动助手。")
            elif column not in self.confirmed:
                match = self.reader.match(panel, column, self.target, moving=False)
                if match is not None:
                    self.confirm(column, match)
                else:
                    since = self.inactive_since.setdefault(column, now)
                    if now - since >= STOP_VERIFY_SECONDS:
                        raise RunStopped(f"第 {column + 1} 列已经停下，无法确认三格符合目标。")
                    return None

        if self.complete:
            # Check the whole board together after the last reel settles.
            matches = [self.reader.match(panel, col, self.target or JOKER, moving=False) for col in range(3)]
            if any(match is None for match in matches):
                raise RunStopped("三列已停，当前画面无法复核整盘九格。")
            self.confirmed = {column: match.symbols for column, match in enumerate(matches)}
            return None

        options = []
        for column, is_active in enumerate(active):
            if is_active:
                match = self.reader.match(panel, column, self.target)
                if match is not None:
                    options.append((column, match))
        if not options:
            return None
        return min(options, key=lambda option: (option[1].error, option[0]))

    def clicked(self, column, match, now):
        if self.target is None and match.symbol is not None:
            self.target = match.symbol
            print(f"本轮统一匹配{SYMBOLS[self.target]}。", flush=True)
        self.pending = (column, now)

    @property
    def complete(self):
        return len(self.confirmed) == 3


class MouseInput(ct.Structure):
    _fields_ = [
        ("dx", win.LONG),
        ("dy", win.LONG),
        ("mouse_data", win.DWORD),
        ("flags", win.DWORD),
        ("time", win.DWORD),
        ("extra_info", ct.c_size_t),
    ]


class Input(ct.Structure):
    _fields_ = [("kind", win.DWORD), ("mouse", MouseInput)]


@dataclass(frozen=True)
class Viewport:
    x: float
    y: float
    scale: float

    def screen_point(self, x, y):
        return round(self.x + x * self.scale), round(self.y + y * self.scale)

    @property
    def capture_rect(self):
        left, top = self.screen_point(PANEL_X, PANEL_Y)
        right, bottom = self.screen_point(PANEL_X + PANEL_W, PANEL_Y + PANEL_H)
        return {"left": left, "top": top, "width": right - left, "height": bottom - top}


def capture_panel(grabber, viewport):
    captured = np.asarray(grabber.grab(viewport.capture_rect))
    panel = cv2.cvtColor(captured, cv2.COLOR_BGRA2BGR)
    if panel.shape[:2] != (PANEL_H, PANEL_W):
        panel = cv2.resize(panel, (PANEL_W, PANEL_H), interpolation=cv2.INTER_LINEAR)
    return panel


class GameWindow:
    def __init__(self):
        self.api = ct.WinDLL("user32", use_last_error=True)
        signatures = {
            "SetThreadDpiAwarenessContext": ((win.HANDLE,), win.HANDLE),
            "FindWindowW": ((win.LPCWSTR, win.LPCWSTR), win.HWND),
            "GetForegroundWindow": ((), win.HWND),
            "IsWindow": ((win.HWND,), win.BOOL),
            "IsIconic": ((win.HWND,), win.BOOL),
            "GetClientRect": ((win.HWND, ct.POINTER(win.RECT)), win.BOOL),
            "ClientToScreen": ((win.HWND, ct.POINTER(win.POINT)), win.BOOL),
            "GetAsyncKeyState": ((ct.c_int,), win.SHORT),
            "WindowFromPoint": ((win.POINT,), win.HWND),
            "GetAncestor": ((win.HWND, win.UINT), win.HWND),
            "GetSystemMetrics": ((ct.c_int,), ct.c_int),
            "SendInput": ((win.UINT, ct.POINTER(Input), ct.c_int), win.UINT),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self.api, name)
            function.argtypes = args
            function.restype = result
        self.api.SetThreadDpiAwarenessContext(win.HANDLE(-4))  # Per-monitor DPI aware v2.
        self.handle = self.api.FindWindowW(None, "Slotbound")
        if not self.handle:
            raise RunStopped("请先打开 Slotbound 游戏窗口。")

    def foreground(self):
        return self.api.GetForegroundWindow() == self.handle and not self.api.IsIconic(self.handle)

    def viewport(self):
        rect, origin = win.RECT(), win.POINT()
        if not self.api.GetClientRect(self.handle, ct.byref(rect)) or not self.api.ClientToScreen(self.handle, ct.byref(origin)):
            raise ct.WinError(ct.get_last_error())
        width, height = rect.right - rect.left, rect.bottom - rect.top
        scale = min(width / CLIENT_SIZE[0], height / CLIENT_SIZE[1])
        return Viewport(
            origin.x + (width - CLIENT_SIZE[0] * scale) / 2,
            origin.y + (height - CLIENT_SIZE[1] * scale) / 2,
            scale,
        )

    def click_stop(self, viewport, column, frame_started):
        if not self.foreground() or self.viewport() != viewport:
            return False
        x, y = viewport.screen_point(PANEL_X + COLUMN_CENTERS[column], PANEL_Y + STOP_CENTER_Y)
        hit = self.api.WindowFromPoint(win.POINT(x, y))
        if not hit or self.api.GetAncestor(hit, 2) != self.handle:
            return False
        left, top, width, height = (self.api.GetSystemMetrics(index) for index in (76, 77, 78, 79))
        x = round((x - left) * 65535 / (width - 1))
        y = round((y - top) * 65535 / (height - 1))
        events = (Input * 3)(
            Input(0, MouseInput(x, y, 0, 0xC001, 0, 0)),
            Input(0, MouseInput(0, 0, 0, 0x0002, 0, 0)),
            Input(0, MouseInput(0, 0, 0, 0x0004, 0, 0)),
        )
        if time.perf_counter() - frame_started > CLICK_FRAME_MAX_AGE:
            return False
        if self.api.SendInput(len(events), events, ct.sizeof(Input)) != len(events):
            raise RunStopped("Windows 未能完整发送 STOP 点击，请检查这一列的状态。")
        return True


@dataclass(frozen=True)
class LiveStatus:
    phase: str
    target: str | None
    confirmed: tuple[int, ...] = ()
    pending: int | None = None
    symbols: tuple[tuple[str, ...], ...] = ((), (), ())


def run_live(reader, target, timeout=DEFAULT_TIMEOUT, *, on_status=None, stop_requested=None):
    game = GameWindow()
    spin = Spin(reader, target)

    previous = None

    def report(phase):
        nonlocal previous
        if on_status is not None:
            pending = spin.pending[0] if spin.pending else None
            symbols = tuple(spin.confirmed.get(column, ()) for column in range(3))
            status = LiveStatus(phase, spin.target, tuple(sorted(spin.confirmed)), pending, symbols)
            if status != previous:
                on_status(status)
                previous = status

    label = SYMBOLS[target] if target else "任意一种"
    print(f"本轮目标为{label}。请切回有红色 STOP 的 Slotbound 窗口。Esc 退出。", flush=True)
    deadline = time.perf_counter() + timeout
    with MSS() as grabber:
        while time.perf_counter() < deadline:
            if (stop_requested and stop_requested()) or (game.api.GetAsyncKeyState(0x1B) & 0x8000):
                print("已退出。")
                report("stopped")
                return 0
            if not game.api.IsWindow(game.handle):
                raise RunStopped("Slotbound 窗口已关闭。")
            if not game.foreground():
                report("waiting_window")
                time.sleep(0.035)
                continue
            viewport = game.viewport()
            frame_started = time.perf_counter()
            panel = capture_panel(grabber, viewport)
            choice = spin.choose(panel, time.perf_counter())
            if spin.complete:
                if spin.target:
                    print(f"完成，九格都符合{SYMBOLS[spin.target]}目标。")
                else:
                    print("完成，九格都是小丑帽。")
                report("complete")
                return 0
            if choice is not None and not (stop_requested and stop_requested()) and game.click_stop(viewport, choice[0], frame_started):
                spin.clicked(*choice, time.perf_counter())
            report("spinning" if spin.seen_stop else "waiting_spin")
            time.sleep(0.002)
    raise RunStopped(f"已等待 {timeout:g} 秒，确认了 {len(spin.confirmed)} 列。")


def inspect_frame(reader, file, target):
    # imdecode preserves Windows filenames that contain Chinese characters.
    frame = cv2.imdecode(np.fromfile(file, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise RunStopped("无法读取这张截图。")
    dimensions = frame.shape[:2]
    if dimensions == (752, 1282):
        frame = frame[31:751, 1:1281]
    if frame.shape[:2] == (720, 1280):
        frame = frame[PANEL_Y:PANEL_Y + PANEL_H, PANEL_X:PANEL_X + PANEL_W]
    if frame.shape[:2] != (PANEL_H, PANEL_W):
        raise RunStopped("离线检查需要 1280×720 客户区、1282×752 窗口截图或 261×316 转轴裁图。")
    for column, active in enumerate(reader.stop_buttons(frame)):
        match = reader.match(frame, column, target, moving=active)
        result = match.description() if match else "无已确认三连"
        print(f"第 {column + 1} 列  STOP {'亮' if active else '灭'}  {result}")


def main():
    parser = argparse.ArgumentParser(description="Slotbound 九个格子同图标停转助手")
    aliases = {**{label: name for name, label in SYMBOLS.items()}, **{name: name for name in SYMBOLS}}
    targets = ("任意", "any", *aliases)
    parser.add_argument("--target", choices=targets,
                        help="选定共同图标。小丑帽可代替任意图标，自动模式由普通图标确定目标。")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="最多等待的秒数，默认 300。")
    parser.add_argument("--inspect", type=Path, metavar="截图路径", help="只读截图，显示三列识别结果。")
    args = parser.parse_args()
    if not np.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout 需要是大于零的有限秒数")
    try:
        choice = args.target
        if choice is None and not args.inspect and sys.stdin.isatty():
            print("可选图标 " + "、".join(SYMBOLS.values()))
            choice = input("输入目标图标，直接回车自动选择 > ").strip() or "任意"
            if choice not in targets:
                raise RunStopped("请输入上面列出的图标名称。")
        target = aliases.get(choice)
        reader = load_reader()
        if args.inspect:
            inspect_frame(reader, args.inspect, target)
            return 0
        return run_live(reader, target, args.timeout)
    except (RunStopped, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
