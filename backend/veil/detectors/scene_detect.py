from __future__ import annotations

from pathlib import Path
from scenedetect import ContentDetector, SceneManager, open_video


def detect_scene_boundaries(
    video_path: str | Path,
    threshold: float = 27.0,
    min_scene_len_frames: int = 15,
) -> list[float]:
    """
    Detect scene cut timestamps (in seconds) using PySceneDetect ContentDetector.
    Returns sorted internal boundary timestamps (excluding 0.0 and total end).
    """
    video = open_video(str(video_path))
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold, min_scene_len=min_scene_len_frames))
    scene_manager.detect_scenes(video=video, show_progress=False)
    scene_list = scene_manager.get_scene_list()

    boundaries: list[float] = []
    for idx, (start_tc, _end_tc) in enumerate(scene_list):
        if idx == 0:
            continue
        boundaries.append(round(start_tc.get_seconds(), 3))
    return sorted(set(boundaries))
