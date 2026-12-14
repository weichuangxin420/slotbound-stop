"""Replays for the guarded restart menu sequence without Windows input."""

from dataclasses import dataclass
import unittest
from unittest.mock import patch

import numpy as np

import slotbound_talent_menu as menu
from slotbound_stop import RunStopped


@dataclass(frozen=True)
class Hit:
    text: str
    x: float = 640
    y: float = 0
    score: float = 0.99


@dataclass(frozen=True)
class Screen:
    labels: dict
    profession: bool = False
    pause: bool = False
    confirmation: bool = False


def menu_screens():
    return [
        Screen({}, profession=True),
        Screen({(730, 140): (Hit("暂停"),)}, profession=True, pause=True),
        Screen({
            (550, 528): (Hit("返回主菜单?"),),
            (470, 618): (Hit("是"),),
        }, profession=True, confirmation=True),
        Screen({
            (520, 285): (Hit("PL", 625), Hit("LAY", 685)),
            (515, 365): (Hit("OPTTON"),),
        }),
        Screen({(512, 390): (Hit("Endless"),), (510, 326): (Hit("CAMPATGN"),)}),
        Screen({(574, 502): (Hit("深漆洞座"),), (530, 48): (Hit("STAGE"),)}),
        Screen({
            (515, 42): (Hit("STAGE", 619), Hit("2", 726)),
            (516, 393): (Hit("ENDESS"),),
            (676, 514): (Hit("DATA"),),
            (584, 562): (Hit("无尽"),),
            (745, 557): (Hit("波次", 812), Hit("210", 867)),
        }),
        Screen({}, profession=True),
    ]


class Replay:
    def __init__(self, screens):
        self.screens = screens
        self.stage = 0
        self.actions = []
        self.clock = 0

    def capture(self, grabber, viewport):
        frame = np.full((720, 1280, 3), self.stage, dtype=np.uint8)
        screen = self.screens[self.stage]
        if screen.pause:
            for x, y in menu.PAUSE_X_BACKGROUND:
                frame[y - 2:y + 3, x - 2:x + 3] = (47, 34, 46)
            for x, y in menu.PAUSE_X_STROKE:
                frame[y - 2:y + 3, x - 2:x + 3] = (68, 52, 61)
        if screen.confirmation:
            frame[506:510, 330:950] = (90, 160, 236)
        return frame

    def is_profession_screen(self, frame):
        return self.screens[frame[0, 0, 0]].profession

    def hits(self, frame, *, offset, scale=1):
        return self.screens[frame[0, 0, 0]].labels.get(offset, ())

    def press_key(self, key, *, viewport):
        self.actions.append(key)
        self.stage += 1
        return True

    def click_menu(self, viewport, x, y):
        self.actions.append((x, y))
        if self.stage + 1 < len(self.screens):
            self.stage += 1
        return True

    def move_mouse(self, viewport, x, y):
        return (x, y) == menu.MENU_CURSOR_PARK

    def advance_time(self, seconds):
        self.clock += seconds

    def restart(self, check_ready=lambda: None):
        with (
            patch.object(menu, "capture_client", self.capture),
            patch.object(menu.time, "perf_counter", lambda: self.clock),
            patch.object(menu.time, "sleep", self.advance_time),
        ):
            menu.restart_to_profession(self, None, None, self, check_ready)


class RestartMenuTests(unittest.TestCase):
    def test_clicks_each_menu_choice_in_order_and_waits_for_transfer(self):
        replay = Replay(menu_screens())
        replay.restart()
        self.assertEqual(replay.actions, [
            "escape", (614, 185), (515, 645), (640, 320), (640, 430), (640, 529), (640, 583),
        ])
        self.assertEqual(replay.stage, 7)

    def test_ignores_confirmation_question_when_yes_button_is_missing(self):
        screens = menu_screens()
        screens[2].labels[(470, 618)] = (Hit("是否退出"),)
        replay = Replay(screens)
        with self.assertRaisesRegex(RunStopped, "「是」"):
            replay.restart()
        self.assertEqual(replay.actions, ["escape", (614, 185)])

    def test_does_not_accept_play_text_visible_before_previous_click(self):
        screens = menu_screens()
        screens[2] = Screen(screens[2].labels | screens[3].labels, confirmation=True)
        replay = Replay(screens)
        with self.assertRaisesRegex(RunStopped, "「Play」"):
            replay.restart()
        self.assertEqual(replay.actions, ["escape", (614, 185), (515, 645)])

    def test_does_not_click_save_data_title_or_empty_slot(self):
        screens = menu_screens()
        screens[6].labels.pop((745, 557))
        replay = Replay(screens)
        with self.assertRaisesRegex(RunStopped, "Save Data"):
            replay.restart()
        self.assertEqual(replay.actions[-1], (640, 529))
        self.assertEqual(replay.stage, 6)

    def test_cancellation_blocks_even_the_first_escape(self):
        replay = Replay(menu_screens())

        def cancel():
            raise RunStopped("已停止")

        with self.assertRaisesRegex(RunStopped, "已停止"):
            replay.restart(cancel)
        self.assertEqual(replay.actions, [])

    def test_transfer_screen_never_receives_menu_click(self):
        replay = Replay([Screen({}, profession=True), Screen({(730, 140): (Hit("暂停"),)}, profession=True)])
        with self.assertRaisesRegex(RunStopped, "「X」"):
            replay.restart()
        self.assertEqual(replay.actions, ["escape"])


if __name__ == "__main__":
    unittest.main()
