"""Exercise talent scanning and match decisions without real inputs."""

from contextlib import nullcontext
import unittest
from unittest.mock import Mock, patch

import slotbound_talent as talent


class TalentTests(unittest.TestCase):
    def test_chinese_targets_are_deduplicated_and_invalid_names_are_rejected(self):
        self.assertEqual(talent.parse_talent_targets("血浴、多才多艺, 血浴"), talent.DEFAULT_TALENTS)
        for invalid in ("abcd", "，，", "血浴、", ["囍"], ["血浴", 1]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                talent.parse_talent_targets(invalid)

    def test_stale_tooltip_prevents_attributing_it_to_another_card(self):
        game = Mock()
        reader = Mock()
        reader.tooltip_box.return_value = (520, 486, 240, 100)
        with patch.object(talent, "capture_client"), patch.object(talent.time, "sleep"):
            result = talent._hover_read(game, None, None, reader, (640, 475), lambda: None)
        self.assertIsNone(result)
        game.move_mouse.assert_called_once_with(None, *talent.NEUTRAL_POINT)
        reader.tooltip_name.assert_not_called()

    def test_requires_two_matching_consecutive_reads(self):
        reader = Mock()
        reader.tooltip_box.return_value = None
        for results, expected in (
            (("血浴", None, "血浴"), None),
            (("血浴", "速攻", "血仇"), None),
            (("血浴", "血浴"), "血浴"),
        ):
            game = Mock()
            reader.tooltip_name.side_effect = results
            with patch.object(talent, "capture_client"), patch.object(talent.time, "sleep"):
                result = talent._hover_read(game, None, None, reader, (640, 475), lambda: None)
            self.assertEqual(result, expected)
            self.assertEqual([event.args for event in game.move_mouse.call_args_list], [
                (None, *talent.NEUTRAL_POINT), (None, 640, 475),
            ])

    def exercise_worker(self, readings, cancelled=None):
        game = Mock()
        game.api.GetAsyncKeyState.return_value = 0
        statuses = []
        collection = Mock()
        collection.names.return_value = ()
        with (
            patch.object(talent, "MSS", return_value=nullcontext(None)),
            patch.object(talent, "GameWindow", return_value=game),
            patch.object(talent, "TalentScreenReader"),
            patch.object(talent, "capture_client"),
            patch.object(talent, "_hover_read", side_effect=readings) as hover,
            patch.object(talent, "restart_to_profession") as restart,
            patch.object(talent.time, "sleep"),
        ):
            def stop_requested():
                if cancelled is not None:
                    return cancelled(hover, statuses)
                return restart.called

            talent.run_talent_live(on_status=statuses.append, stop_requested=stop_requested, collection=collection)
        return statuses, collection, hover, restart

    def test_first_hit_stops_without_advancing_to_other_card(self):
        statuses, collection, hover, restart = self.exercise_worker(("血浴",))
        self.assertEqual(statuses[-1].phase, "talent_found")
        self.assertIn("血浴", statuses[-1].message)
        collection.record_many.assert_called_once_with(["血浴"])
        self.assertEqual(hover.call_count, 1)
        restart.assert_not_called()

    def test_target_on_other_card_stops_even_if_one_is_unreadable(self):
        statuses, _, _, restart = self.exercise_worker((None, "多才多艺"))
        self.assertEqual(statuses[-1].phase, "talent_found")
        self.assertIn("多才多艺", statuses[-1].message)
        restart.assert_not_called()

    def test_two_non_targets_trigger_a_reroll(self):
        statuses, collection, _, restart = self.exercise_worker(("血仇", "速攻"))
        collection.record_many.assert_called_once_with(["血仇", "速攻"])
        self.assertIn("talent_rerolling", [status.phase for status in statuses])
        restart.assert_called_once()

    def test_unreadable_card_stops_after_one_pass(self):
        statuses, collection, hover, restart = self.exercise_worker((None, "速攻"))
        self.assertEqual(statuses[-1].phase, "stopped")
        self.assertIn("未能确认", statuses[-1].message)
        self.assertEqual([event.args[4] for event in hover.call_args_list], list(talent.TALENT_HOVER_POINTS))
        collection.record_many.assert_called_once_with(["速攻"])
        restart.assert_not_called()

    def test_verified_reroll_checks_the_next_pair(self):
        statuses, _, hover, restart = self.exercise_worker(
            ("血仇", "速攻", "血浴"), cancelled=lambda *_: False,
        )
        self.assertEqual(statuses[-1].phase, "talent_found")
        self.assertEqual(hover.call_count, 3)
        restart.assert_called_once()

    def test_cancellation_during_read_stops_before_reroll(self):
        statuses, collection, _, restart = self.exercise_worker(
            ("速攻", "血仇"), cancelled=lambda hover, _: hover.call_count >= 2,
        )
        self.assertEqual(statuses[-1].phase, "stopped")
        collection.record_many.assert_not_called()
        restart.assert_not_called()


if __name__ == "__main__":
    unittest.main()
