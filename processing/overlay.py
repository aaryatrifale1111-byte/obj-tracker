"""Drawing helpers for tracking results (masks, boxes, IDs, HUD text).

Kept separate from live_pipeline.py so it needs only numpy and OpenCV.
"""

import cv2
import numpy as np

_PALETTE = [
    (66, 135, 245), (60, 200, 90), (245, 170, 50),
    (200, 80, 220), (60, 210, 230), (240, 90, 90),
]


def scale_result_to(result, frame):
    """
    The pipeline may work on a smaller copy of the frame. Return a result
    whose masks and boxes are scaled up to `frame`, so they can be drawn on
    the full-resolution picture shown to the user.
    """
    h, w = frame.shape[:2]
    sh, sw = result["frame"].shape[:2]
    if (sh, sw) == (h, w):
        return result
    fx, fy = w / sw, h / sh
    masks = {
        obj_id: cv2.resize(
            m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        for obj_id, m in result["masks"].items()
    }
    boxes = {
        obj_id: (x1 * fx, y1 * fy, x2 * fx, y2 * fy)
        for obj_id, (x1, y1, x2, y2) in result["boxes"].items()
    }
    return {**result, "frame": frame, "masks": masks, "boxes": boxes}


def draw_result(result, hud_lines=()):
    """Return a new BGR image with masks, boxes, IDs and HUD text drawn."""
    out = result["frame"].copy()

    for obj_id, mask in result["masks"].items():
        color = _PALETTE[(obj_id - 1) % len(_PALETTE)]
        m = mask.astype(bool)
        if m.any():
            out[m] = (0.5 * out[m] + 0.5 * np.array(color)).astype(np.uint8)

    for obj_id, (x1, y1, x2, y2) in result["boxes"].items():
        color = _PALETTE[(obj_id - 1) % len(_PALETTE)]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, color, 2)
        cv2.putText(
            out, f"ID {obj_id}", (p1[0], max(18, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA,
        )

    for i, line in enumerate(hud_lines):
        # dark outline first, so the white text stays readable on bright scenes
        cv2.putText(
            out, line, (10, 24 + 22 * i),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 5, cv2.LINE_AA,
        )
        cv2.putText(
            out, line, (10, 24 + 22 * i),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
        )

    return out
