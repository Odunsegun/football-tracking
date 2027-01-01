"""Provenance and team colours in the compact video layout."""

import unittest
import numpy as np

from trackers.presentation import GOLD, LIME, RED, WHITE, render_presentation


class PresentationTests(unittest.TestCase):
    def test_ball_source_and_cluster_order(self):
        frames = [np.zeros((900, 1600, 3), np.uint8) for _ in range(2)]
        tracks = {
            "players": [{}, {}],
            "referees": [{}, {}],
            "ball": [{1: {"bbox": [490, 400, 510, 420]}}] * 2,
        }
        render_presentation(frames, tracks, [2, 1], [True, False], {1: WHITE, 2: RED})
        self.assertEqual(frames[0].shape, (1000, 1600, 3))
        self.assertTrue((frames[0][380:440, 470:530] == LIME).all(axis=-1).any())
        self.assertTrue((frames[1][380:440, 470:530] == GOLD).all(axis=-1).any())
        self.assertTupleEqual(tuple(frames[0][949, 600]), RED)
        self.assertTupleEqual(tuple(frames[1][949, 600]), WHITE)

    def test_wrong_geometry_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "1600 x 900"):
            render_presentation([np.zeros((20, 20, 3), np.uint8)], {}, [], [], {1: RED, 2: WHITE})
