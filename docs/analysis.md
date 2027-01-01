# What changes when the tracker waits?

[Back to the project](../README.md) · [Replay script](../analysis/replay.py) · [Results JSON](results.json) · [Test cases](../tests/test_possession.py)

In the Spain–France clip, an opponent can run past the ball without ever controlling it. Assigning it to whoever looks closest in a single frame makes the red marker jump. I tested how much that behaviour changes when a new player has to stay closest for several frames.

## Replaying the same play

The experiment fixes the inputs and varies only the number of consecutive frames needed to confirm possession. Every run starts with a new [PlayerBallAssigner](../player_ball_assigner/player_ball_assigner.py) and reads the same [cached tracks](../stubs/track_stubs.pkl).

1. Fill missing ball boxes with the same coordinate interpolation used in the video pipeline.
2. Find the nearest player using the distance from the ball centre to the closer bottom corner of the player's box. A candidate must be less than 70 pixels away.
3. Keep the previous owner while a new candidate builds a streak. A gap or a different candidate breaks the streak.
4. Count changes between consecutive assigned player IDs, excluding the first assignment. A held ID still counts as the current owner even if it has left the frame.

| Confirmation window | Owner changes in 868 frames | Earliest switch delay |
| ---: | ---: | ---: |
| 1 frame | 94 | 0 frames |
| 2 frames | 47 | 1 frame |
| **3 frames** | **33** | **2 frames** |
| 4 frames | 27 | 3 frames |
| 5 frames | 19 | 4 frames |

The three-frame rule produced 61 fewer changes, a **64.9% reduction** relative to immediate assignment. Longer windows suppress more changes but can hide real one-touch passes. Three frames is the setting used in the project. Selecting the best window would require labelled touches and possession changes.

## Ten frames under pressure

![The first row switches from 10 to 4 to 9 to 4 to 9. The second row holds 10 until 9 is confirmed at frame 81.](media/ownership.png)

At frame 76, track 4 briefly becomes the nearest player. Tracks 4 and 9 then alternate. Only at frame 81 has track 9 won three consecutive frames. The ball position is already interpolated by then, so the sequence shows how the rule behaves under uncertainty. Frame numbers start at zero. The numbers are track IDs. They can differ from shirt numbers.

## Where the estimates can fail

| Observation | Consequence |
| --- | --- |
| The cache contains 11,559 player boxes and 278 referee boxes across 868 frames. | The same player appears many times. Overlap and re-entry can also give one player multiple track IDs. |
| The ball has a stored box in 250 frames. Interpolation fills 618 frames across 70 gaps, the longest lasting 49 frames. | A smooth path can still miss a pass or deflection. These counts describe the cache and cannot establish detection recall. |
| In 94 frames the held owner is missing from the visible player tracks. | [Team control](../player_ball_assigner/control.py) carries the last team forward and leaves the player marker off. This keeps one team entry per frame. The count happens to equal the immediate-switch total, but the two count different events. |
| The calibration uses four fixed image points and a 24 fps clock. The source averages about 25 fps. | The displayed speeds and distances are rough estimates. Camera pans, calibration error and changes in track ID can distort them. |

Team percentages count frames assigned to one of the two kit clusters. Before the first assignment the presentation view shows dashes and the detailed view defaults to an even split. The percentages describe this short clip and cannot be compared with official match possession.

A useful next experiment would label short passes and contested touches by hand, then measure missed changes, false changes and time to confirmation. I would also mark long ball gaps as unknown and report coverage alongside accuracy.

## Detector validation

The [checkpoint](../models/best.pt) stores the following aggregate bounding-box metrics from training. The replay script reads them directly from `train_metrics`. It does not perform a new test-set evaluation.

| Precision | Recall | mAP50 | mAP50–95 |
| ---: | ---: | ---: | ---: |
| 73.87% | 72.56% | 75.99% | 45.13% |

The four detector classes are ball, goalkeeper, player and referee. mAP50 evaluates detections at an overlap threshold of 0.50. mAP50–95 averages over thresholds from 0.50 through 0.95. Neither metric measures whether an ID follows the right player or a pass goes to the right team.

The repository's [dataset directory](../training/Football-Analyst-v2-4) contains 7,744 training images, 560 validation images and 108 test images. The [YOLOv5 notebook](../training/football_training_yolo_v5.ipynb) is an earlier experiment. The [course report](../Course_Project__VCLab____Ontario_Tech_University.pdf) describes the switch to a smaller YOLOv8 model after repeated Colab interruptions. The video pipeline uses Supervision's ByteTrack implementation.

## Running the pipeline

The example was tested on Linux with Python 3.12 and CPU PyTorch. Both cached and fresh runs produced 868 decodable frames at 1600 × 900. The exported AVI uses 24 fps. The [presentation view](../trackers/presentation.py) adds a 100-pixel panel below the image. Its 1280 × 800 MP4 uses the cached run. The README preview is a cropped extract with a legend and frame numbers added for viewing.

```bash
git clone --depth 1 https://github.com/Odunsegun/football-tracking.git
cd football-tracking
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Then run these commands from the project root.

```bash
python -m pip install -r requirements.txt
python -m analysis.replay --checkpoint
python -m unittest discover -s tests -v
python main.py --presentation --output output_videos/replay.avi
python main.py --output output_videos/detailed.avi
python main.py --fresh --output output_videos/fresh.avi
```

- **Statistics only.** `python -m analysis.replay` reads the reference cache without decoding the video. The optional `--checkpoint` flag adds the stored detector metrics. The script verifies the files against the published sample hashes.
- **Presentation.** A green ring means the cache has a ball box. A dashed amber ring marks a filled position. The cyan triangle marks the visible owner. Red and white show the two kit clusters and their share of assigned frames.
- **Cached render.** Keep the original `input_videos/Spain_vs_France 2024.mp4`, `models/best.pt` and both `stubs/*.pkl` files together. Only load trusted model and pickle files. No Roboflow account is needed for the demo.
- **Fresh render.** `--fresh` recomputes detections, IDs and optical flow while leaving the reference caches intact. Track IDs and assignments can differ. Use a separate output filename to keep earlier results.
- **Memory.** The program holds all decoded frames in memory, about 3.5 GiB before model and processing overhead. The detailed view renders overlays in batches of 24. The statistics command is the lighter option.
- **Other matches.** Change the input path, use fresh inference and revisit the [calibration points](../view_transformer/view_transformer.py), camera mask, timing, distance threshold and manual team and referee IDs. This example is tuned to a single clip.

## Sources

- Israel Odunaiya, [Football Player and Ball Tracking System](../Course_Project__VCLab____Ontario_Tech_University.pdf), Ontario Tech University. The course project credits Code in a Jiffy for tutorial guidance.
- [Football Analyst v2, version 4](https://universe.roboflow.com/football-analyst/football-analyst-v2/dataset/4) on Roboflow Universe. The [dataset configuration](../training/Football-Analyst-v2-4/data.yaml) lists CC BY 4.0.
- Spain v France, Euro 2024 semi-final. The course report credits Footballia for the source footage. The video is an annotated excerpt of the [input clip](../input_videos/Spain_vs_France%202024.mp4).
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [Supervision](https://github.com/roboflow/supervision), [OpenCV](https://github.com/opencv/opencv) and [scikit-learn](https://github.com/scikit-learn/scikit-learn).
