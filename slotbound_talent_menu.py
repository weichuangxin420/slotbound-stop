"""Advance Slotbound's restart menus using verified, one-time actions."""

from dataclasses import dataclass
import re
import time
import unicodedata

import cv2

from slotbound_stop import CLIENT_SIZE, RunStopped, capture_client


MENU_TIMEOUT = 12.0
PROFESSION_TIMEOUT = 35.0
POLL_INTERVAL = 0.15
MIN_LABEL_SCORE = 0.80
MENU_CURSOR_PARK = (1190, 646)
PAUSE_X_STROKE = ((599, 172), (628, 172), (614, 188), (600, 203), (628, 203))
PAUSE_X_BACKGROUND = ((614, 172), (614, 205), (592, 187), (638, 187))
SAVE_WAVE_REGION = (745, 557, 895, 608)
DEEP_CAVE_LABELS = ("深邃洞窟", "深漆洞座", "deep cave", "deep cavern")


@dataclass(frozen=True)
class MenuLabel:
    region: tuple[int, int, int, int]
    aliases: tuple[str, ...]
    score: float = MIN_LABEL_SCORE
    scale: int = 1


@dataclass(frozen=True)
class MenuStep:
    label: str
    point: tuple[int, int]
    labels: tuple[MenuLabel, ...]


PAUSE_MENU = MenuStep("X", (614, 185), (
    MenuLabel((730, 140, 895, 241), ("pause", "paused", "暂停")),
))
CONFIRM_MENU = MenuStep("是", (515, 645), (
    MenuLabel((550, 528, 730, 595), ("返回主菜单", "返回主菜单?", "return to main menu", "return to main menu?")),
    MenuLabel((470, 618, 559, 675), ("是", "yes")),
))
SAVE_MENU = MenuStep("Save Data", (640, 583), (
    MenuLabel((515, 42, 757, 104), ("stage 2",)),
    MenuLabel((516, 393, 761, 441), ("endless", "endess", "无尽")),
    MenuLabel((676, 514, 793, 557), ("data", "数据")),
    MenuLabel((584, 562, 666, 601), ("无尽", "endless")),
))
MENU_STEPS = (
    PAUSE_MENU,
    CONFIRM_MENU,
    MenuStep("Play", (640, 320), (
        MenuLabel((520, 285, 760, 345), ("play", "pllay", "开始游戏")),
        MenuLabel((515, 365, 768, 420), ("option", "optton", "设置")),
    )),
    MenuStep("Endless", (640, 430), (
        MenuLabel((512, 390, 768, 457), ("endless", "无尽", "无尽模式")),
        MenuLabel((510, 326, 775, 380), ("campaign", "campatgn", "战役"), scale=2),
    )),
    MenuStep("深邃洞窟", (640, 529), (
        MenuLabel((574, 502, 708, 552), DEEP_CAVE_LABELS, 0.65),
        MenuLabel((530, 48, 752, 116), ("stage", "stagee", "关卡")),
    )),
    SAVE_MENU,
)


def _menu_label(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def _read_line(frame, reader, region, min_score, scale=1):
    left, top, right, bottom = region
    hits = reader.hits(frame[top:bottom, left:right], offset=(left, top), scale=scale)
    visible = [hit for hit in hits if hit.score >= min_score]
    if not visible or max(hit.y for hit in visible) - min(hit.y for hit in visible) > 12:
        return ""
    return "".join(_menu_label(hit.text) for hit in sorted(visible, key=lambda hit: hit.x))


def _labels_match(step, frame, reader):
    for label in step.labels:
        found = _read_line(frame, reader, label.region, label.score, label.scale)
        if found not in {_menu_label(alias) for alias in label.aliases}:
            return False
    return True


def _patch_color(frame, x, y):
    return cv2.mean(frame[y - 2:y + 3, x - 2:x + 3])[:3]


def _confirm_panel(frame):
    band = frame[503:518, 340:940].astype("int16")
    blue, green, red = band.transpose(2, 0, 1)
    orange = (red > 165) & (red - green > 25) & (green - blue > 20)
    return orange.mean(axis=1).max() >= 0.75


def _pause_icon(frame):
    x_background = tuple(_patch_color(frame, *point) for point in PAUSE_X_BACKGROUND)
    if not all(15 < green < 110 and blue - green >= 6 and red - green >= 6 for blue, green, red in x_background):
        return False
    background_green = max(color[1] for color in x_background)
    return all(_patch_color(frame, *point)[1] >= background_green + 9 for point in PAUSE_X_STROKE)


def pause_overlay_visible(frame):
    """Check for pause or confirmation overlay geometry without running OCR."""
    if frame.shape[:2] != CLIENT_SIZE[::-1]:
        return False
    return _confirm_panel(frame) or _pause_icon(frame)


def _menu_visible(step, frame, reader):
    if frame.shape[:2] != CLIENT_SIZE[::-1]:
        return False
    if step is PAUSE_MENU:
        return not _confirm_panel(frame) and _pause_icon(frame) and _labels_match(step, frame, reader)
    if step is CONFIRM_MENU:
        return _confirm_panel(frame) and _labels_match(step, frame, reader)
    if reader.is_profession_screen(frame) or not _labels_match(step, frame, reader):
        return False
    if step is SAVE_MENU:
        wave = _read_line(frame, reader, SAVE_WAVE_REGION, MIN_LABEL_SCORE)
        return re.fullmatch(r"(?:波次|wave)[1-9][0-9]*", wave) is not None
    return True


def _button_still_visible(grabber, viewport, reader, check_ready, step, frame):
    x, y = step.point
    check_ready()
    fresh = capture_client(grabber, viewport)
    if step is PAUSE_MENU:
        return not _confirm_panel(fresh) and _pause_icon(fresh)
    if step is CONFIRM_MENU and not _confirm_panel(fresh):
        return False
    if step is not CONFIRM_MENU and reader.is_profession_screen(fresh):
        return False
    regions = [(x - 8, y - 8, x + 9, y + 9), *(label.region for label in step.labels)]
    if step is SAVE_MENU:
        regions.append(SAVE_WAVE_REGION)
    for left, top, right, bottom in regions:
        a = frame[top:bottom, left:right]
        b = fresh[top:bottom, left:right]
        if max(cv2.mean(cv2.absdiff(a, b))[:3]) > 8:
            return False
    return True


def _advance_menu(game, grabber, viewport, reader, check_ready, step, previous_frame):
    """Click a newly visible menu control after two matching observations."""
    if _menu_visible(step, previous_frame, reader):
        raise RunStopped(f"「{step.label}」在进入此步骤前已经可见，无法确认游戏已切换菜单。")
    # The cursor glow from the preceding click can cover text on the next page.
    check_ready()
    if not game.move_mouse(viewport, *MENU_CURSOR_PARK):
        raise RunStopped(f"无法移开鼠标确认「{step.label}」。")
    deadline = time.perf_counter() + MENU_TIMEOUT
    previously_visible = False
    while time.perf_counter() < deadline:
        check_ready()
        frame = capture_client(grabber, viewport)
        visible = _menu_visible(step, frame, reader)
        if visible and previously_visible:
            if _button_still_visible(grabber, viewport, reader, check_ready, step, frame):
                check_ready()
                if not game.click_menu(viewport, *step.point):
                    raise RunStopped(f"无法点击菜单中的「{step.label}」。")
                return frame
        previously_visible = visible
        time.sleep(POLL_INTERVAL)
    if step is PAUSE_MENU:
        raise RunStopped("发送 Esc 后无法确认暂停菜单中的「X」。")
    raise RunStopped(f"无法确认菜单新出现的「{step.label}」，已暂停重开。")


def _wait_for_profession(grabber, viewport, reader, check_ready):
    deadline = time.perf_counter() + PROFESSION_TIMEOUT
    previously_visible = False
    while time.perf_counter() < deadline:
        check_ready()
        frame = capture_client(grabber, viewport)
        visible = not pause_overlay_visible(frame) and reader.is_profession_screen(frame)
        if visible and previously_visible:
            return
        previously_visible = visible
        time.sleep(POLL_INTERVAL)
    raise RunStopped("点击 Save Data 后未能确认重新进入职业转职界面。")


def restart_to_profession(game, grabber, viewport, reader, check_ready, on_step=None):
    """Verify each restart choice and return after the next profession screen appears."""
    check_ready()
    initial = capture_client(grabber, viewport)
    if pause_overlay_visible(initial) or not reader.is_profession_screen(initial):
        raise RunStopped("职业转职界面已变化，已暂停重开。")
    check_ready()
    if not game.press_key("escape", viewport=viewport):
        raise RunStopped("无法将 Esc 发送到 Slotbound。")

    previous_frame = initial
    for step in MENU_STEPS:
        if on_step is not None:
            on_step(f"等待菜单中的「{step.label}」。")
        previous_frame = _advance_menu(game, grabber, viewport, reader, check_ready, step, previous_frame)
    if on_step is not None:
        on_step("已点击 Save Data，等待职业转职界面。")
    _wait_for_profession(grabber, viewport, reader, check_ready)
