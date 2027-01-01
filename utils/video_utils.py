import cv2


def read_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    try:
        if not cap.isOpened():
            raise OSError(f"Could not open video {video_path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames


def save_video(output_video_frames, output_video_path):
    if not output_video_frames:
        raise ValueError("No video frames to save.")
    height, width = output_video_frames[0].shape[:2]
    writer = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*"XVID"), 24, (width, height))
    try:
        if not writer.isOpened():
            raise OSError(f"Could not create video {output_video_path}")
        for frame in output_video_frames:
            writer.write(frame)
    finally:
        writer.release()
