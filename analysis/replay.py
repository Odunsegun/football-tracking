"""Compare confirmation windows on the same cached Spain–France tracks."""

import argparse
import hashlib
import itertools
import json
import pickle
from pathlib import Path

from ultralytics import YOLO

from player_ball_assigner import PlayerBallAssigner
from trackers import Tracker


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "stubs/track_stubs.pkl"
CHECKPOINT = ROOT / "models/best.pt"
# Pin this experiment to the files used for the published measurements.
SAMPLE_SHA256 = "cab2d85f9cdce04c6339cc629e78a8cdbcd6c437af4be3be32c44e2bf7bc0e1b"
MODEL_SHA256 = "172ded2533f242672c08fc36abdf5d198f4a7448b4fd30b5b85cc062d05212e1"


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path.name} differs from the published experiment. Restore the original file.")


def read_sample():
    verify(SAMPLE, SAMPLE_SHA256)
    with SAMPLE.open("rb") as src:
        return pickle.load(src)


def replay(players, ball, window):
    """Return one owner ID per frame, including any held or unconfirmed states."""
    assigner = PlayerBallAssigner()
    assigner.frames_required_to_switch = window
    owners = []
    for visible, position in zip(players, ball, strict=True):
        owner = assigner.assign_ball_to_player(visible, position[1]["bbox"])
        owners.append(None if owner is None else int(owner))
    return owners


def count_changes(owners):
    """Count changes between adjacent confirmed IDs. Initial acquisition is free."""
    return sum(
        prev is not None and cur is not None and prev != cur
        for prev, cur in itertools.pairwise(owners)
    )


def compare(tracks):
    players = tracks["players"]
    observed = [bool(entry.get(1, {}).get("bbox")) for entry in tracks["ball"]]
    gaps = [len(list(run)) for detected, run in itertools.groupby(observed) if not detected]
    ball = Tracker.interpolate_ball_positions(tracks["ball"])
    sequences = {n: replay(players, ball, n) for n in range(1, 6)}
    changes = {str(n): count_changes(ids) for n, ids in sequences.items()}
    baseline = changes["1"]
    return {
        "frames": len(players),
        "player_boxes": sum(map(len, players)),
        "referee_boxes": sum(map(len, tracks["referees"])),
        "ball_boxes_before_fill": sum(observed),
        "filled_frames": len(players) - sum(observed),
        "missing_runs": len(gaps),
        "longest_gap_frames": max(gaps, default=0),
        "owner_changes_by_confirmation_frames": changes,
        "fewer_changes_percent_1_vs_3": round(100 * (baseline - changes["3"]) / baseline, 1)
        if baseline else None,
        "held_owner_absent_frames_3": sum(
            owner is not None and owner not in visible
            for owner, visible in zip(sequences[3], players)
        ),
        "example": {
            "frame_index": list(range(74, 84)),
            "one_frame": sequences[1][74:84],
            "three_frames": sequences[3][74:84],
            "ball_detected": observed[74:84],
        },
    }


def checkpoint_metrics():
    """Read metrics saved during training. This does not run a new evaluation."""
    verify(CHECKPOINT, MODEL_SHA256)
    metrics = YOLO(str(CHECKPOINT)).ckpt["train_metrics"]
    return {key: value for key, value in metrics.items() if key.startswith("metrics/")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="store_true", help="Include the detector's stored box metrics.")
    args = parser.parse_args()
    results = {"clip": compare(read_sample())}
    if args.checkpoint:
        results["checkpoint"] = checkpoint_metrics()
    print(json.dumps(results, indent=2))
