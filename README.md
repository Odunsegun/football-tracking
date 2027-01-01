# Football tracking & possession analysis

I built a Python pipeline that tracks players and estimates possession from a single broadcast camera using YOLOv8, ByteTrack and OpenCV. Watch the cyan triangle move from **track 2 to track 5** as Spain plays the ball through midfield.

[**Download replay · 36 s**](docs/media/spain-france.mp4?raw=1) &nbsp; · &nbsp; [Results & method](docs/analysis.md) &nbsp; · &nbsp; [Project report](Course_Project__VCLab____Ontario_Tech_University.pdf) &nbsp; · &nbsp; [Portfolio](https://profile-nine-sepia.vercel.app/projects/football-tracking/)

![Spain v France at Euro 2024. A cyan triangle moves from track 2 to track 5. A green ring turns amber when the model loses sight of the ball.](docs/media/spain-france.webp)

**Green ring** · detected ball &nbsp; / &nbsp; **Dashed amber ring** · estimated position &nbsp; / &nbsp; **Numbers** · track IDs

## When should possession change?

During a challenge, the nearest player can change several times in a fraction of a second. I made the tracker wait until the **same challenger is closest for three consecutive frames** before moving the possession marker.

Across 868 frames, immediate assignment switched owners **94 times**. The three-frame rule cut that to **33**. The trade-off is a two-frame delay on a clean switch. A brief touch can disappear entirely.

![Frames 74 to 83. Immediate assignment changes four times between tracks 10, 4 and 9. Three-frame confirmation changes once, from 10 to 9 at frame 81. Ball positions from frame 77 onward in this window are interpolated.](docs/media/ownership.png)

At frame 81, track 9 wins its third consecutive frame. The switch count measures stability. Testing correctness would require hand-labelled possession data. [Reproduce the comparison](analysis/replay.py) or [inspect the frame values](docs/results.json).

## How the replay works

| Stage | What the code does |
| --- | --- |
| [Detect and track](trackers/tracker.py) | YOLOv8 detects players, goalkeepers, referees and the ball. ByteTrack assigns IDs to players and referees. Goalkeepers join the player group. |
| [Separate the teams](team_assigner/team_assigner.py) | K-means separates shirt colours from the background, then groups players by kit. The team label stays with the track ID. |
| [Estimate possession](player_ball_assigner/player_ball_assigner.py) | The pipeline fills gaps in the ball path, checks the distance to each player's feet and confirms changes over time. |
| [Estimate movement](speed_and_distance_estimator/speed_and_distance_estimator.py) | [Optical flow](camera_movement_estimator/camera_movement_estimator.py) estimates camera motion. A [perspective transform](view_transformer/view_transformer.py) maps positions onto the pitch before distance and speed are calculated. |

The saved [YOLOv8 checkpoint](models/best.pt) reports **76.0% mAP50** and **45.1% mAP50–95** across four classes. These scores evaluate bounding boxes. The [analysis notes](docs/analysis.md) explain the separate limits of the tracking and movement estimates.

## Run the example

Use Python 3.12 in a virtual environment. Run these commands from the repository root with the supplied sample files.

```bash
python -m pip install -r requirements.txt
python -m analysis.replay --checkpoint
python -m unittest discover -s tests
python main.py --presentation --output output_videos/replay.avi
```

The [presentation view](trackers/presentation.py) shows possession and ball status. Omit `--presentation` for speed, distance and camera motion. Both views reuse saved tracks by default. Add `--fresh` to run YOLOv8, ByteTrack and optical flow again. [Setup, memory use and calibration](docs/analysis.md#running-the-pipeline)

---

**Israel Odunaiya** · Computer Vision, Ontario Tech University  
Built with guidance from Code in a Jiffy. [Dataset, footage and credits](docs/analysis.md#sources)
