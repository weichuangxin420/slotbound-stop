# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "mss>=10.1,<11",
#     "numpy>=2,<3",
#     "opencv-python-headless>=4.10,<5",
# ]
# ///
"""Collect labeled templates from the player's local Slotbound window."""

import argparse
from pathlib import Path
import sys
import time

import cv2
from mss import MSS
import numpy as np

from slotbound_stop import (
    COLUMN_CENTERS,
    GameWindow,
    RunStopped,
    SYMBOLS,
    TEMPLATE_FILE,
    capture_panel,
    red_stop_fraction,
)


SAMPLES = Path(__file__).resolve().parent / ".slotbound-calibration"
SAMPLE_SIZE = 72


def read_png(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def write_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RunStopped("无法保存校准图像。")
    encoded.tofile(path)


def background_mask(image):
    background = np.median(image[:, [0, -1]], axis=(0, 1))
    distance = np.linalg.norm(image.astype(np.float32) - background, axis=2)
    return (distance > 54).astype(np.uint8)


def candidate_images(panel):
    top_edge = 18
    half = SAMPLE_SIZE // 2
    for x in COLUMN_CENTERS:
        reel = panel[top_edge:255, x - 35:x + 35]
        _, _, components, _ = cv2.connectedComponentsWithStats(background_mask(reel))
        for left, top, width, height, area in components[1:]:
            if not (30 <= width <= 68 and 30 <= height <= 68 and area >= 450):
                continue
            if left == 0 or left + width == reel.shape[1] or top == 0 or top + height == reel.shape[0]:
                continue
            y = top_edge + top + height // 2
            if half <= y <= 265 - half:
                yield panel[y - half:y + half, x - half:x + half].copy()


def fingerprint(image):
    small = cv2.resize(image, (12, 12), interpolation=cv2.INTER_AREA)
    return (small // 24).tobytes()


def sample_paths(folder):
    return sorted(folder.glob("sample-*.png"))


def draw_gallery(folder, paths):
    columns, cell_width, cell_height = 8, 84, 98
    rows = (len(paths) + columns - 1) // columns
    sheet = np.full((rows * cell_height, columns * cell_width, 3), 244, dtype=np.uint8)
    for index, path in enumerate(paths):
        row, col = divmod(index, columns)
        x, y = col * cell_width + 6, row * cell_height + 4
        sheet[y:y + SAMPLE_SIZE, x:x + SAMPLE_SIZE] = read_png(path)
        cv2.putText(sheet, path.stem.removeprefix("sample-"), (x + 13, y + 89),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (58, 48, 72), 1, cv2.LINE_AA)
    gallery = folder / "gallery.png"
    write_png(gallery, sheet)
    return gallery


def save_samples(folder, frames):
    folder.mkdir(parents=True, exist_ok=True)
    previous = sample_paths(folder)
    known = {fingerprint(read_png(path)) for path in previous}
    next_id = max((int(path.stem.removeprefix("sample-")) for path in previous), default=0) + 1
    for panel in frames:
        for image in candidate_images(panel):
            signature = fingerprint(image)
            if signature in known:
                continue
            write_png(folder / f"sample-{next_id:04}.png", image)
            known.add(signature)
            next_id += 1
    paths = sample_paths(folder)
    if not paths:
        raise RunStopped("画面里没有找到完整图标。请在手动停转时重新采样。")
    x = COLUMN_CENTERS[0]
    write_png(folder / "stop-label.png", frames[0][276:298, x - 27:x + 27])
    return draw_gallery(folder, paths), len(paths) - len(previous)


def capture(count):
    game = GameWindow()
    print("请切回 Slotbound 并进入三个红色 STOP 都可见的手动停转状态。", flush=True)
    deadline = time.monotonic() + 35
    panels = []
    with MSS() as grabber:
        while len(panels) < count and time.monotonic() < deadline:
            if not game.foreground():
                time.sleep(0.05)
                continue
            panel = capture_panel(grabber, game.viewport())
            if all(red_stop_fraction(panel, x) >= 0.50 for x in COLUMN_CENTERS):
                if not panels or not np.array_equal(panel, panels[-1]):
                    panels.append(panel)
                time.sleep(0.075)
            else:
                time.sleep(0.025)
    if not panels:
        raise RunStopped("没有采到三个红色 STOP。请在手动停转状态重新运行采样。")
    gallery, added = save_samples(SAMPLES, panels)
    print(f"新增 {added} 个样本。打开样本图记下每种图标的编号。\n{gallery}")


def load_sample(folder, number):
    path = folder / f"sample-{number:04}.png"
    if not path.is_file():
        raise RunStopped(f"样本 {number:04} 不存在。")
    image = read_png(path)
    if image is None or image.shape != (SAMPLE_SIZE, SAMPLE_SIZE, 3):
        raise RunStopped(f"样本 {number:04} 的尺寸不符合预期。")
    return image


def build_templates(folder, destination, ids):
    if len(set(ids)) != len(SYMBOLS):
        raise RunStopped("请给七种图标各选一个不同的样本编号。")
    button = folder / "stop-label.png"
    if not button.is_file():
        raise RunStopped("请先运行 capture 采样。")
    label = read_png(button)
    if label is None or label.shape != (22, 54, 3):
        raise RunStopped("STOP 样本无效。请重新采样。")
    templates = {"stop_label": cv2.cvtColor(label, cv2.COLOR_BGR2GRAY)}
    for name, number in zip(SYMBOLS, ids, strict=True):
        image = load_sample(folder, number)
        templates[name] = image
        templates[f"{name}_mask"] = cv2.dilate(background_mask(image), np.ones((3, 3), np.uint8))
    pending = destination.with_suffix(".npz.tmp")
    with pending.open("wb") as file:
        np.savez_compressed(file, **templates)
    pending.replace(destination)


def read_ids():
    if not (SAMPLES / "gallery.png").is_file():
        raise RunStopped("请先运行 capture 采样。")
    print(f"从这里选择样本编号\n{SAMPLES / 'gallery.png'}")
    ids = []
    for label in SYMBOLS.values():
        while True:
            raw = input(f"{label}的编号 > ").strip()
            if raw.isdecimal():
                number = int(raw)
                if number not in ids and (SAMPLES / f"sample-{number:04}.png").is_file():
                    ids.append(number)
                    break
            print("请输入样本图上尚未使用的编号。")
    return ids


def main():
    parser = argparse.ArgumentParser(description="用自己的 Slotbound 画面校准图标识别")
    commands = parser.add_subparsers(dest="command", required=True)
    capture_parser = commands.add_parser("capture", help="从手动停转画面采样")
    capture_parser.add_argument("--count", type=int, default=20, choices=range(1, 51), metavar="1-50")
    build_parser = commands.add_parser("build", help="根据选定的样本生成识别模板")
    build_parser.add_argument("--ids", nargs=len(SYMBOLS), type=int, metavar="编号",
                              help="依次输入王冠、盾牌、弓箭、法师帽、长枪、马、小丑帽的编号")
    args = parser.parse_args()
    try:
        if args.command == "capture":
            capture(args.count)
        else:
            build_templates(SAMPLES, TEMPLATE_FILE, args.ids or read_ids())
            print(f"校准完成 {TEMPLATE_FILE}")
    except (OSError, RunStopped) as error:
        print(error, file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
