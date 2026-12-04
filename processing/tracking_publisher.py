"""
Tracking data sender: one small JSON message per processed frame over UDP,
for a separate app on the same PC (e.g. a SmarAct piezo stage controller
doing autofocus and centering).

Message (all positions/sizes in FULL-RESOLUTION camera-frame pixels, i.e.
the frame exactly as the camera delivered it, before any resizing):

    {"frame": 1234, "t": 1732615000.12, "valid": true, "id": 1,
     "cx": 812.4, "cy": 640.1, "sharp": 153.2, "area": 18450,
     "w": 4096, "h": 3072}

  cx, cy  centroid of the SAM2 mask
  sharp   variance of the Laplacian of the grayscale frame, over the mask
          pixels only (computed on the full-resolution frame, cropped to the
          mask's bounding box first)
  area    number of mask pixels (full-resolution equivalent)
  id      tracking ID the values belong to (lowest active ID = first target)
  valid   false when tracking is lost / the mask is empty; then id, cx, cy,
          sharp and area are null, the rest is still filled in

Sending is fire-and-forget: a non-blocking UDP socket, every error ignored.
If nobody listens, packets are simply dropped. Only the standard library
plus numpy/OpenCV (already part of the app) are used.
"""

import json
import socket
import threading
import time

import cv2
import numpy as np

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5005


class TrackingPublisher:

    def __init__(self, host=DEFAULT_HOST, port=DEFAULT_PORT, enabled=False):
        self.host = host
        self.port = int(port)
        # Plain bool: the GUI thread may flip it while tracking runs.
        self.enabled = bool(enabled)
        self.sent = 0
        self.errors = 0
        self._sock = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def _socket(self):
        if self._sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setblocking(False)   # never wait on the network
            self._sock = sock
        return self._sock

    def close(self):
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None

    # ------------------------------------------------------------------
    def publish(self, result, full_frame, frame_number):
        """
        Build and send the message for one processed frame. Never raises:
        any problem (bad data, no listener, closed socket) is swallowed so
        the tracking loop can't be slowed down or crashed by it.

        result:      LiveTrackingPipeline.process_frame() result
        full_frame:  the frame exactly as received from the camera
        """
        if not self.enabled:
            return None
        try:
            message = build_message(result, full_frame, frame_number)
            data = json.dumps(message, separators=(",", ":")).encode("utf-8")
            with self._lock:
                self._socket().sendto(data, (self.host, self.port))
            self.sent += 1
            return message
        except Exception:   # noqa: BLE001 - must never disturb tracking
            self.errors += 1
            return None


# ----------------------------------------------------------------------
def _to_gray(image):
    """Grayscale view of the camera frame, keeping its bit depth."""
    if image.ndim == 3:
        if image.shape[2] == 1:
            return image[:, :, 0]
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def build_message(result, full_frame, frame_number, now=None):
    """Compute the message dict (no sending). See module docstring."""
    full_h, full_w = full_frame.shape[:2]
    message = {
        "frame": int(frame_number),
        "t": time.time() if now is None else now,
        "valid": False,
        "id": None,
        "cx": None,
        "cy": None,
        "sharp": None,
        "area": None,
        "w": int(full_w),
        "h": int(full_h),
    }

    # The target: lowest active ID that has a non-empty mask this frame.
    masks = result.get("masks", {})
    obj_id, mask = None, None
    for candidate in sorted(result.get("active_ids", [])):
        m = masks.get(candidate)
        if m is not None and m.any():
            obj_id, mask = candidate, m.astype(bool)
            break
    if mask is None:
        return message

    mh, mw = mask.shape
    fx, fy = full_w / mw, full_h / mh          # mask pixels -> full-res pixels

    ys, xs = np.nonzero(mask)
    # centroid of pixel centres, mapped to full-resolution pixel coordinates
    cx = (xs.mean() + 0.5) * fx - 0.5
    cy = (ys.mean() + 0.5) * fy - 0.5
    area = int(round(xs.size * fx * fy))

    # Sharpness on the full-resolution frame, cropped to the mask's box.
    mx1, mx2 = int(xs.min()), int(xs.max()) + 1      # box in mask pixels
    my1, my2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(np.floor(mx1 * fx)), min(full_w, int(np.ceil(mx2 * fx)))
    y1, y2 = int(np.floor(my1 * fy)), min(full_h, int(np.ceil(my2 * fy)))
    crop = _to_gray(full_frame[y1:y2, x1:x2]).astype(np.float32)
    lap = cv2.Laplacian(crop, cv2.CV_32F, ksize=1)
    # the mask over exactly that box, scaled to full resolution
    sub = mask[my1:my2, mx1:mx2]
    sub = cv2.resize(
        sub.astype(np.uint8), (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    values = lap[sub]
    sharp = float(values.var()) if values.size else None

    message.update({
        "valid": True,
        "id": int(obj_id),
        "cx": round(float(cx), 2),
        "cy": round(float(cy), 2),
        "sharp": None if sharp is None else round(sharp, 3),
        "area": area,
    })
    return message
