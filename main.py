"""Render the Spain–France example from cached tracks or fresh detections."""

import argparse
from pathlib import Path

import numpy as np

from camera_movement_estimator import CameraMovementEstimator
from player_ball_assigner.control import assign_control
from speed_and_distance_estimator import SpeedAndDistance_Estimator
from team_assigner import TeamAssigner
from trackers import Tracker
from trackers.presentation import render_presentation
from utils import read_video, save_video
from view_transformer import ViewTransformer


SOURCE = Path("input_videos/Spain_vs_France 2024.mp4")
TRACKS = Path("stubs/track_stubs.pkl")
MOTION = Path("stubs/camera_movement_stub.pkl")
OUTPUT = Path("output_videos/output_video.avi")


def main(fresh=False, output=OUTPUT, presentation=False):
    if output.resolve() == SOURCE.resolve() or output.suffix.lower() != ".avi":
        raise ValueError("Choose a separate .avi output path.")
    if not fresh and not (TRACKS.exists() and MOTION.exists()):
        raise FileNotFoundError("Restore both sample caches or run with --fresh.")

    frames = read_video(str(SOURCE))
    if not frames:
        raise ValueError(f"Could not read {SOURCE}. Run this from the repository root.")

    tracker = Tracker("models/best.pt")
    tracks = tracker.get_object_tracks(
        frames, read_from_stub=not fresh, stub_path=None if fresh else str(TRACKS)
    )
    camera = CameraMovementEstimator(frames[0])
    movement = camera.get_camera_movement(
        frames, read_from_stub=not fresh, stub_path=None if fresh else str(MOTION)
    )
    frame_counts = [len(movement)] + [len(tracks[k]) for k in ("players", "referees", "ball")]
    if any(count != len(frames) for count in frame_counts):
        raise ValueError("Track or camera cache does not match the video length. Use --fresh.")

    tracker.add_position_to_tracks(tracks)
    camera.add_adjust_positions_to_tracks(tracks, movement)
    ViewTransformer().add_transformed_position_to_tracks(tracks)
    observed = [bool(b.get(1, {}).get("bbox")) for b in tracks["ball"]]
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])
    speed = SpeedAndDistance_Estimator()
    speed.add_speed_and_distance_to_tracks(tracks)

    # The original clip uses fixed team IDs for two tracks. Keep cluster labels
    # deterministic on repeat runs in the same environment.
    np.random.seed(0)
    teams = TeamAssigner()
    teams.assign_team_color(frames[0], tracks["players"][0])
    for frame, players, referees in zip(frames, tracks["players"], tracks["referees"]):
        for player_id, player in players.items():
            team = teams.get_player_team(frame, player["bbox"], player_id)
            player.update(team=team, team_color=teams.team_colors[team])
        for referee_id in (25, 33, 762):
            if referee_id in referees:
                referees[referee_id].update(team=-1, team_color=(0, 255, 255))

    control = assign_control(tracks["players"], tracks["ball"])
    output.parent.mkdir(parents=True, exist_ok=True)
    if presentation:
        render_presentation(frames, tracks, control, observed, teams.team_colors)
    else:
        # Render in batches so full-size frame copies only live for one batch.
        for first in range(0, len(frames), 24):
            batch = slice(first, first + 24)
            subset = {kind: entries[batch] for kind, entries in tracks.items()}
            annotated = tracker.draw_annotations(frames[batch], subset, control, frame_offset=first)
            annotated = camera.draw_camera_movement(annotated, movement[batch])
            frames[batch] = speed.draw_speed_and_distance(annotated, subset)
    save_video(frames, str(output))
    print(f"Wrote {len(frames)} frames to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Recompute tracks and camera motion without replacing the sample caches.")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Path to an AVI file.")
    parser.add_argument("--presentation", action="store_true", help="Show owner, ball source and team share in a compact replay.")
    args = parser.parse_args()
    main(args.fresh, args.output, args.presentation)
