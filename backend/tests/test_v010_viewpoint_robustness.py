from __future__ import annotations

import numpy as np

from veil.detectors.pose_fallback import (
    PoseObservation,
    _classify_viewpoint_and_torso,
    project_body_relative_box,
)
from veil.processing.person_tracker import _estimate_sensitive_box_from_person


def test_pose_viewpoint_classifier_distinguishes_frontal_lateral_rear_cropped() -> None:
    scores = np.full(17, 2.0, dtype=np.float32)

    # 1. Frontal: wide shoulders + visible nose/eyes
    pts_front = np.zeros((17, 3), dtype=np.float32)
    pts_front[0] = [300, 100, 1.0]   # nose
    pts_front[5] = [240, 170, 1.0]   # L shoulder
    pts_front[6] = [360, 170, 1.0]   # R shoulder (span=120, torso_h=150 -> ratio=0.80)
    pts_front[11] = [255, 320, 1.0]  # L hip
    pts_front[12] = [345, 320, 1.0]  # R hip
    obs_f = _classify_viewpoint_and_torso(pts_front, scores, (200, 80, 200, 420), 1280, 720)
    assert obs_f.viewpoint == "frontal"
    assert obs_f.uncertainty < 0.25
    assert obs_f.torso_frame is not None and obs_f.anatomical_box is not None

    # 2. Lateral / Side profile: foreshortened shoulders (span=20 vs torso_h=160 -> ratio=0.125)
    pts_side = pts_front.copy()
    pts_side[5] = [290, 170, 1.0]
    pts_side[6] = [310, 170, 1.0]
    pts_side[11] = [292, 330, 1.0]
    pts_side[12] = [308, 330, 1.0]
    obs_s = _classify_viewpoint_and_torso(pts_side, scores, (250, 80, 100, 420), 1280, 720)
    assert obs_s.viewpoint == "lateral"
    assert obs_s.uncertainty > obs_f.uncertainty
    assert obs_s.anatomical_box is not None

    # 3. Rear: wide shoulders + hips, NO face keypoints visible
    pts_rear = pts_front.copy()
    pts_rear[0, 2] = 0.0
    pts_rear[1, 2] = 0.0
    pts_rear[2, 2] = 0.0
    obs_r = _classify_viewpoint_and_torso(pts_rear, scores, (200, 80, 200, 420), 1280, 720)
    assert obs_r.viewpoint == "rear"
    assert obs_r.uncertainty > obs_f.uncertainty

    # 4. Cropped: only shoulders visible, touching frame edge
    pts_crop = np.zeros((17, 3), dtype=np.float32)
    pts_crop[5] = [240, 560, 1.0]
    pts_crop[6] = [360, 560, 1.0]
    obs_c = _classify_viewpoint_and_torso(pts_crop, scores, (200, 500, 200, 220), 1280, 720)
    assert obs_c.viewpoint == "cropped"
    assert obs_c.uncertainty >= 0.60


def test_body_relative_projection_expands_conservatively_under_uncertainty() -> None:
    torso = (400.0, 300.0, 120.0, 180.0)
    rel = (0.0, -0.1, 0.7, 0.5)
    box_low_unc = project_body_relative_box(rel, torso, uncertainty=0.10, frame_w=1280, frame_h=720)
    box_high_unc = project_body_relative_box(rel, torso, uncertainty=0.55, frame_w=1280, frame_h=720)

    # Higher viewpoint uncertainty expands coverage conservatively without shifting off-body
    assert box_high_unc[2] * box_high_unc[3] > box_low_unc[2] * box_low_unc[3]

    # Lateral PoseObservation triggers union with pose anatomical box during detector dropout
    pose_lat = PoseObservation(
        viewpoint="lateral", uncertainty=0.45, torso_frame=torso,
        anatomical_box=(330, 190, 140, 220), visible_torso_kps=4,
    )
    est = _estimate_sensitive_box_from_person(
        (300, 100, 200, 420), rel_anchor=None, frame_w=1280, frame_h=720,
        pose_obs=pose_lat, body_rel_anchor=rel, uncertainty=0.45,
    )
    # Must enclose pose anatomical box cleanly
    assert est[0] <= 330 and est[1] <= 190
    assert est[0] + est[2] >= 330 + 140 and est[1] + est[3] >= 190 + 220
