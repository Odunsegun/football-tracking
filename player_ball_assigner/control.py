"""Keep the team possession counter and the video on the same frame."""

import numpy as np

from .player_ball_assigner import PlayerBallAssigner


def assign_control(players_by_frame, ball_by_frame, referee_ids=None):
    """Mark visible owners and return exactly one team label per video frame."""
    if len(players_by_frame) != len(ball_by_frame):
        raise ValueError("The player and ball tracks must have the same frame count.")

    assigner = PlayerBallAssigner()
    control = np.zeros(len(players_by_frame), dtype=np.int8)
    last_team = 0  # No confirmed owner yet.
    for i, (players, ball) in enumerate(zip(players_by_frame, ball_by_frame)):
        owner = assigner.assign_ball_to_player(players, ball[1]["bbox"], referee_ids)
        # A previous owner can disappear during a pan or a track ID change.
        # Keep the last team on these frames without drawing a stale marker.
        if owner is not None and owner in players:
            players[owner]["has_ball"] = True
            last_team = players[owner]["team"]
        control[i] = last_team
    return control
