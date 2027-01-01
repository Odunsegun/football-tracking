"""Check frame-level behaviour and the published reference replay."""

import unittest

from analysis.replay import compare, count_changes, read_sample, replay
from player_ball_assigner import PlayerBallAssigner
from player_ball_assigner.control import assign_control
from trackers import Tracker


def player(x=0, team=1):
    return {"bbox": [x, 0, x + 20, 80], "team": team}


def ball(x=0):
    return {1: {"bbox": [x - 2, 78, x + 2, 82]}}


class PossessionTests(unittest.TestCase):
    def test_three_frames_to_acquire(self):
        self.assertEqual(replay([{2: player()}] * 3, [ball()] * 3, 3), [None, None, 2])

    def test_brief_challenge_does_not_switch(self):
        players = [{2: player(), 5: player(200)}] * 6
        balls = [ball()] * 3 + [ball(200)] * 2 + [ball()]
        self.assertEqual(replay(players, balls, 3), [None, None, 2, 2, 2, 2])

    def test_consecutive_challenger_wins(self):
        players = [{2: player(), 5: player(200)}] * 6
        self.assertEqual(replay(players, [ball()] * 3 + [ball(200)] * 3, 3),
                         [None, None, 2, 2, 2, 5])

    def test_gap_breaks_confirmation(self):
        frames = [{7: player()}, {7: player()}, {}, {7: player()}]
        self.assertEqual(replay(frames, [ball()] * 4, 3), [None] * 4)

    def test_referee_exclusion_and_distance_cutoff(self):
        assigner = PlayerBallAssigner()
        assigner.frames_required_to_switch = 1
        players = {25: player(), 9: player(70)}
        self.assertIsNone(assigner.assign_ball_to_player(players, ball()[1]["bbox"], {25}))
        self.assertEqual(assigner.assign_ball_to_player(players, ball(1)[1]["bbox"], {25}), 9)

    def test_missing_owner_keeps_video_and_team_history_aligned(self):
        frames = [{2: player()} for _ in range(3)] + [{}] + [{5: player(team=2)} for _ in range(3)]
        control = assign_control(frames, [ball()] * 7)
        self.assertEqual(control.tolist(), [0, 0, 1, 1, 1, 1, 2])
        self.assertNotIn("has_ball", frames[4][5])
        self.assertTrue(frames[6][5]["has_ball"])

    def test_length_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            assign_control([{}], [])

    def test_initial_assignment_is_not_a_change(self):
        self.assertEqual(count_changes([None, None, 10, 10, 4, 9, 4, 9]), 4)

    def test_ball_gap_and_leading_missing_frame(self):
        filled = Tracker.interpolate_ball_positions([{}, ball(4), {}, ball(8)])
        self.assertEqual(filled, [ball(4), ball(4), ball(6), ball(8)])

    def test_completely_missing_ball_is_reported(self):
        with self.assertRaisesRegex(ValueError, "No ball detections"):
            Tracker.interpolate_ball_positions([{}, {}])

    def test_published_replay(self):
        results = compare(read_sample())
        self.assertEqual(results["frames"], 868)
        self.assertEqual(results["ball_boxes_before_fill"], 250)
        self.assertEqual(results["owner_changes_by_confirmation_frames"],
                         {"1": 94, "2": 47, "3": 33, "4": 27, "5": 19})
        self.assertEqual(results["held_owner_absent_frames_3"], 94)
        self.assertEqual(results["example"]["three_frames"], [10] * 7 + [9] * 3)


if __name__ == "__main__":
    unittest.main()
