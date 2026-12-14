# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "mss>=10.1,<11",
#     "numpy>=2,<3",
#     "opencv-python-headless>=4.10,<5",
#     "rapidocr-onnxruntime>=1.4,<2",
# ]
# ///
"""Read profession-transfer talents and safely restart until one is found."""

from dataclasses import dataclass
import re
import time

import cv2
from mss import MSS
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from slotbound_stop import (
    GameWindow,
    LiveStatus,
    RunStopped,
    capture_client,
)
from slotbound_talent_collection import TalentCollection, TalentCollectionError, normalize_text
from slotbound_talent_menu import pause_overlay_visible, restart_to_profession


DEFAULT_TALENTS = ("血浴", "多才多艺")
TALENT_HOVER_POINTS = ((640, 475), (895, 475))
NEUTRAL_POINT = (820, 590)
PROFESSION_TITLE = "职业转职"
HOVER_SECONDS = 0.38
HOVER_READ_ATTEMPTS = 3
WINDOW_POLL_SECONDS = 0.12

_TALENT_NAME = re.compile(r"[\u3400-\u9fff]{2,10}")


def parse_talent_targets(value):
    """Validate and deduplicate one or more names in the OCR-supported format."""
    if isinstance(value, str):
        value = re.split(r"[、,，;；\r\n]", value)
    if not isinstance(value, (list, tuple)) or not value or len(value) > 12:
        raise ValueError("请输入 1 到 12 个目标天赋，用顿号或逗号分隔。")
    names = []
    for name in value:
        if not isinstance(name, str) or not _TALENT_NAME.fullmatch(name.strip()):
            raise ValueError("每个目标天赋须为 2 到 10 个汉字，用顿号或逗号分隔。")
        names.append(name.strip())
    return tuple(dict.fromkeys(names))


@dataclass(frozen=True)
class TextHit:
    text: str
    score: float
    x: float
    y: float
    left: float
    top: float
    right: float
    bottom: float


class TalentScreenReader:
    """Recognize the profession-transfer title and hovered tooltip text."""

    def __init__(self, ocr=None):
        self.ocr = ocr or RapidOCR()

    def hits(self, image, *, offset=(0, 0), scale=1):
        if scale != 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        detected = self.ocr(image)
        entries = detected[0] if detected else ()
        offset_x, offset_y = offset
        hits = []
        for entry in entries or ():
            if len(entry) < 3:
                continue
            box, text, score = entry
            if not isinstance(text, str) or float(score) < 0.42:
                continue
            points = np.asarray(box, dtype=float) / scale + (offset_x, offset_y)
            hits.append(TextHit(
                text=normalize_text(text),
                score=float(score),
                x=float(points[:, 0].mean()),
                y=float(points[:, 1].mean()),
                left=float(points[:, 0].min()),
                top=float(points[:, 1].min()),
                right=float(points[:, 0].max()),
                bottom=float(points[:, 1].max()),
            ))
        return tuple(hits)

    def is_profession_screen(self, client):
        """Return true only when the centered profession-transfer title is visible."""
        x1, y1, x2, y2 = 690, 25, 950, 105
        title_hits = self.hits(client[y1:y2, x1:x2], offset=(x1, y1), scale=1)
        return any(hit.text == PROFESSION_TITLE and hit.score >= 0.8 for hit in title_hits)

    def all_text(self, client):
        """Read visible text for menu-step guards."""
        return self.hits(client, scale=1)

    @staticmethod
    def tooltip_box(client, point):
        """Locate a black tooltip beneath the hovered icon."""
        x, y = point
        x0, y0 = max(0, x - 440), y + 2
        region = client[y0:y + 220, x0:x + 440]
        dark = cv2.inRange(region, (0, 0, 0), (12, 12, 12))
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            left, top, width, height = cv2.boundingRect(contour)
            left, top = left + x0, top + y0
            if not (65 <= width and 38 <= height and top <= y + 55):
                continue
            if not (left - 20 <= x <= left + width + 20):
                continue
            if cv2.contourArea(contour) >= 0.84 * width * height:
                boxes.append((left, top, width, height))
        return boxes[0] if len(boxes) == 1 else None

    def tooltip_name(self, client, point):
        """Read the title line of the tooltip attached to the hovered icon."""
        box = self.tooltip_box(client, point)
        if box is None:
            return None
        x, y, width, _ = box
        title = client[y + 4:y + 36, x + 5:x + width - 5]
        gold = cv2.inRange(title, (82, 180, 220), (154, 255, 255))
        ink = cv2.findNonZero(gold)
        if ink is None:
            return None
        left, top, text_width, height = cv2.boundingRect(ink)
        if not (left < 20 and 14 <= text_width and 8 <= height):
            return None
        line = cv2.copyMakeBorder(
            gold[top:top + height, left:left + text_width], 6, 6, 5, 5, cv2.BORDER_CONSTANT,
        )
        line = cv2.cvtColor(line, cv2.COLOR_GRAY2BGR)
        recognized, _ = self.ocr(line, use_det=False, use_cls=False)
        if not recognized or len(recognized) != 1:
            return None
        text, score = recognized[0]
        name = normalize_text(text)
        return name if score >= 0.85 and _TALENT_NAME.fullmatch(name) else None


class TalentCancelled(Exception):
    """The user stopped the talent worker."""


def _hover_read(game, grabber, viewport, reader, point, check_ready):
    """Read two matching frames of a tooltip that appears after this hover."""
    check_ready()
    if not game.move_mouse(viewport, *NEUTRAL_POINT):
        raise RunStopped("无法将鼠标移到卡片外，请把 Slotbound 切到前台。")
    time.sleep(HOVER_SECONDS)
    check_ready()
    baseline = capture_client(grabber, viewport)
    if pause_overlay_visible(baseline) or not reader.is_profession_screen(baseline):
        raise RunStopped("职业转职界面已关闭。")
    if reader.tooltip_box(baseline, point) is not None:
        return None

    check_ready()
    if not game.move_mouse(viewport, *point):
        raise RunStopped("无法悬浮天赋图标，请把 Slotbound 切到前台。")
    time.sleep(HOVER_SECONDS)
    previous_name = None
    for _ in range(HOVER_READ_ATTEMPTS):
        check_ready()
        name = reader.tooltip_name(capture_client(grabber, viewport), point)
        check_ready()
        if name is not None and name == previous_name:
            return name
        previous_name = name
        time.sleep(0.08)
    return None


def run_talent_live(
    target=DEFAULT_TALENTS,
    *,
    on_status=None,
    stop_requested=None,
    collection=None,
    collect_talents=True,
):
    """Check each new pair once and stop on a match or incomplete read."""
    targets = () if target == () and collect_talents else parse_talent_targets(target)
    target_label = "、".join(targets) if targets else "仅收集"
    collection = TalentCollection() if collection is None else collection
    reader = TalentScreenReader()
    game = GameWindow(allow_missing=True)
    previous = None

    def report(phase, message):
        nonlocal previous
        status = LiveStatus(phase, None, message=message, talents=collection.names())
        if on_status is not None and status != previous:
            on_status(status)
            previous = status

    def check_cancelled():
        requested = stop_requested is not None and stop_requested()
        escape = game.handle and game.foreground() and game.api.GetAsyncKeyState(0x1B) & 0x8000
        if requested or escape:
            raise TalentCancelled

    def check_ready():
        check_cancelled()
        if not game.foreground() or game.viewport() != viewport:
            raise RunStopped("游戏失去焦点或窗口位置变化，刷天赋已停止。")

    print(f"开始刷天赋（{target_label}）。", flush=True)
    try:
        with MSS() as grabber:
            while True:
                check_cancelled()
                if not game.handle or not game.api.IsWindow(game.handle):
                    game.find()
                if not game.handle or not game.foreground():
                    report("talent_waiting_window", "请把 Slotbound 切到前台。")
                    time.sleep(WINDOW_POLL_SECONDS)
                    continue

                viewport = game.viewport()
                client = capture_client(grabber, viewport)
                if pause_overlay_visible(client) or not reader.is_profession_screen(client):
                    report("talent_waiting_screen", f"等待职业转职（{target_label}）。")
                    time.sleep(WINDOW_POLL_SECONDS)
                    continue

                report("talent_reading", "检测到职业转职，正在悬浮读取天赋。")
                names = []
                found = None
                for point in TALENT_HOVER_POINTS:
                    name = _hover_read(game, grabber, viewport, reader, point, check_ready)
                    if name is None:
                        continue
                    names.append(name)
                    if name in targets:
                        found = name
                        break

                check_ready()
                if names and collect_talents:
                    try:
                        collection.record_many(names)
                    except TalentCollectionError as error:
                        if found:
                            report("talent_found", f"已找到「{found}」，停在职业转职界面。{error}")
                            return 0
                        raise RunStopped(str(error)) from error

                if found:
                    report("talent_found", f"已找到「{found}」，停在职业转职界面。")
                    return 0
                if len(names) != len(TALENT_HOVER_POINTS):
                    report("stopped", "本轮有天赋未能确认，已停在当前转职界面。")
                    return 0

                listed = "、".join(names)
                report("talent_rerolling", f"本轮读到{listed}，准备重开。")
                restart_to_profession(
                    game, grabber, viewport, reader, check_ready,
                    lambda message: report("talent_rerolling", message),
                )
    except TalentCancelled:
        report("stopped", "已停止刷天赋。")
        return 0
