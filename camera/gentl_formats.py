"""
Pixel-format handling for GenTL frames (numpy only, no camera needed).

Why this exists: 10/12-bit images arrive in 16-bit containers with values
0..1023 / 0..4095. Dropping the low 8 bits (">> 8") makes them nearly black.
The right shift is (bits - 8), where `bits` comes from the PixelFormat name.

convert_frame() always returns a NEW array (never a view of the camera's
buffer, which is recycled as soon as the frame is released):
  * mono formats   -> 2-D uint8 (the app converts to 3 channels after downscaling)
  * Bayer formats  -> 3-channel BGR uint8 at HALF resolution (each 2x2 cell
                      becomes one pixel: cheap and artifact-free)
  * RGB/BGR        -> 3-channel BGR uint8
"""

import re

import numpy as np


class UnsupportedPixelFormat(ValueError):
    pass


_BAYER_OFFSETS = {
    # (row, col) of R, G1, G2, B inside each 2x2 cell
    "RG": ((0, 0), (0, 1), (1, 0), (1, 1)),
    "GR": ((0, 1), (0, 0), (1, 1), (1, 0)),
    "GB": ((1, 0), (0, 0), (1, 1), (0, 1)),
    "BG": ((1, 1), (0, 1), (1, 0), (0, 0)),
}


def parse_pixel_format(fmt):
    """
    Returns {"kind": mono|bayer|rgb|bgr|other, "bits": int|None,
             "pattern": str|None, "packed": bool}
    """
    name = str(fmt)
    info = {"kind": "other", "bits": None, "pattern": None, "packed": False}

    m = re.match(r"^Mono(\d+)", name)
    if m:
        info.update(kind="mono", bits=int(m.group(1)))
    else:
        m = re.match(r"^Bayer(RG|GR|GB|BG)(\d+)", name)
        if m:
            info.update(kind="bayer", pattern=m.group(1), bits=int(m.group(2)))
        else:
            m = re.match(r"^(RGB|BGR)(\d+)", name)
            if m:
                info.update(kind=m.group(1).lower(), bits=int(m.group(2)))

    # Bit-packed mono/Bayer (e.g. Mono12Packed, Mono10p) are not byte-aligned.
    # (RGB8Packed / BGR8Packed are ordinary interleaved pixels, not bit-packed.)
    if info["kind"] in ("mono", "bayer") and info["bits"] not in (8, 16):
        if "Packed" in name or re.search(r"\d+p$", name):
            info["packed"] = True

    return info


def to_uint8(image, bits=None):
    """Scale an integer image to 8 bits using the true bit depth."""
    if image.dtype == np.uint8:
        return image

    if image.dtype == np.uint16:
        depth = bits if bits else 16
        shift = max(0, min(8, depth - 8))
        out = image >> shift
        np.minimum(out, 255, out=out)
        return out.astype(np.uint8)

    image = image.astype(np.float32)
    low, high = float(image.min()), float(image.max())
    if high <= low:
        return np.zeros(image.shape, np.uint8)
    return ((image - low) * (255.0 / (high - low))).astype(np.uint8)


def bayer_to_bgr_half(image, pattern):
    """Half-resolution BGR from a Bayer mosaic (uint8)."""
    h, w = image.shape
    image = image[: h - h % 2, : w - w % 2]

    (rr, rc), (g1r, g1c), (g2r, g2c), (br, bc) = _BAYER_OFFSETS[pattern]
    red = image[rr::2, rc::2]
    green = (
        (image[g1r::2, g1c::2].astype(np.uint16) + image[g2r::2, g2c::2]) >> 1
    ).astype(np.uint8)
    blue = image[br::2, bc::2]

    return np.dstack((blue, green, red))


def convert_frame(data, width, height, channels, fmt):
    """Camera buffer -> owned uint8 image (see module docstring)."""
    info = parse_pixel_format(fmt)

    if info["packed"]:
        raise UnsupportedPixelFormat(
            f"Bit-packed pixel format '{fmt}' is not supported. In the camera "
            "settings choose an unpacked format such as Mono8 or Mono12."
        )

    expected = width * height * channels
    if data.size != expected:
        raise UnsupportedPixelFormat(
            f"Unexpected buffer size for '{fmt}': got {data.size} values, "
            f"expected {expected} ({width}x{height}x{channels})."
        )

    if channels == 1:
        image = data.reshape(height, width)
        image8 = to_uint8(image, info["bits"])

        if info["kind"] == "bayer":
            return bayer_to_bgr_half(image8, info["pattern"])

        return image8.copy() if image8 is image else image8

    if channels == 3:
        image = data.reshape(height, width, 3)
        image8 = to_uint8(image, info["bits"])

        if info["kind"] == "bgr":
            return image8.copy() if image8 is image else image8

        # RGB (or unknown 3-channel) -> BGR; the reversed slice is copied.
        return np.ascontiguousarray(image8[:, :, ::-1])

    raise UnsupportedPixelFormat(
        f"Unsupported format: {fmt}, channels: {channels}"
    )
