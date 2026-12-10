"""Putting the generated mouth back: upstream's face-parsing blend, in numpy.

Upstream MuseTalk 1.5 (musetalk/utils/blending.py get_image and
musetalk/utils/face_parsing FaceParsing, mode "jaw") does it with PIL and
torch: crop a square 1.5 times the face box around it, find the skin and lips
in it with BiSeNet, grow the skin down over the jaw with a cone-shaped
dilation, keep that only inside the face box and only in the crop's lower
half, blur it, and blend the generated face into the frame through it. This is
the same with OpenCV and numpy; BiSeNet runs as an ONNX model.

The mask depends only on the frame and its face box, not on the generated
face, so the pipeline makes it once per source frame and reuses it.
"""

import numpy as np

PARSE_SIZE = 512
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def crop_box(box, expand=1.5):
    """upstream get_crop_box: a square of side 2 * int(max(w, h) // 2 * expand)
    around the box's centre (may reach outside the frame)."""
    x, y, x1, y1 = box
    xc, yc = (x + x1) // 2, (y + y1) // 2
    s = int(max(x1 - x, y1 - y) // 2 * expand)
    return [xc - s, yc - s, xc + s, yc + s]


def crop_padded(img, box):
    """PIL's Image.crop: the box's pixels, black where it leaves the image."""
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    out = np.zeros((y1 - y0, x1 - x0) + img.shape[2:], dtype=img.dtype)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def jaw_kernel():
    """FaceParsing's dilation kernel: a 33 x 33 cone, widening downwards from
    the middle row, with a 12-row stem under it."""
    cone, tail = 21, 12
    size = cone + tail
    kernel = np.zeros((size, size), dtype=np.uint8)
    cx = size // 2
    for row in range(cone):
        if row < cone // 2:
            continue
        width = 2 * (row - cone // 2) + 1
        kernel[row, cx - width // 2:cx + width // 2 + 1] = 1
    base = int(kernel[cone - 1].sum())
    for row in range(cone, size):
        kernel[row, max(0, cx - base // 2):min(size, cx + base // 2 + 1)] = 1
    return kernel


def cheek_mask(left=90, right=90):
    """255 on the 512-pixel parse's outer columns (the cheeks), 0 between."""
    import cv2

    mask = np.zeros((PARSE_SIZE, PARSE_SIZE), dtype=np.uint8)
    c = PARSE_SIZE // 2
    cv2.rectangle(mask, (0, 0), (c - left, PARSE_SIZE), 255, -1)
    cv2.rectangle(mask, (c + right, 0), (PARSE_SIZE, PARSE_SIZE), 255, -1)
    return mask


def parse_input(face_large_bgr):
    """BiSeNet's input: RGB at 512 x 512, ImageNet-normalised, NCHW."""
    import cv2

    h = face_large_bgr.shape[0]
    interp = cv2.INTER_AREA if h > PARSE_SIZE else cv2.INTER_LINEAR
    img = cv2.resize(face_large_bgr, (PARSE_SIZE, PARSE_SIZE), interpolation=interp)
    x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - _MEAN) / _STD
    return x.transpose(2, 0, 1)[None]


def jaw_mask(parsing, kernel, cheeks):
    """FaceParsing.__call__ mode "jaw" on the argmax labels (512 x 512):
    skin (1) dilated down over the jaw, eroded sideways on the cheeks, minus
    the nose (10), plus the mouth and lips (11, 12, 13). 255 / 0, uint8."""
    import cv2

    skin = (parsing == 1).astype(np.uint8) * 255
    dilated = cv2.dilate(skin, kernel, iterations=1)
    eroded = cv2.erode(dilated, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 3)), iterations=2)
    region = cv2.bitwise_or(cv2.bitwise_and(eroded, cheeks), cv2.bitwise_and(dilated, cv2.bitwise_not(cheeks)))
    out = np.zeros_like(skin)
    out[(region == 255) & (parsing != 10)] = 255
    out[np.isin(parsing, (11, 12, 13))] = 255
    return out


def blend_mask(parse_mask, box, cbox, upper_boundary_ratio=0.5):
    """get_image's mask, from the 512-pixel parse: back to the crop's size,
    kept inside the face box and below the crop's upper_boundary_ratio,
    Gaussian-blurred. float32 in [0, 1], the crop's shape."""
    import cv2

    x, y, x1, y1 = box
    xs, ys, xe, ye = cbox
    side = xe - xs
    interp = cv2.INTER_CUBIC if side >= PARSE_SIZE else cv2.INTER_AREA
    full = cv2.resize(parse_mask, (side, ye - ys), interpolation=interp)
    mask = np.zeros_like(full)
    mask[y - ys:y1 - ys, x - xs:x1 - xs] = full[y - ys:y1 - ys, x - xs:x1 - xs]
    mask[:int(mask.shape[0] * upper_boundary_ratio)] = 0
    k = int(0.05 * side // 2 * 2) + 1
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask.astype(np.float32) / 255.0


def paste(frame, face, box, cbox, mask):
    """get_image's last steps: the generated face (already the face box's size)
    pasted into the crop, the crop pasted into the frame through the mask."""
    x, y, x1, y1 = box
    xs, ys, xe, ye = cbox
    large = crop_padded(frame, cbox)
    large[y - ys:y1 - ys, x - xs:x1 - xs] = face
    h, w = frame.shape[:2]
    fx0, fy0, fx1, fy1 = max(0, xs), max(0, ys), min(w, xe), min(h, ye)
    if fx1 <= fx0 or fy1 <= fy0:
        return frame
    m = mask[fy0 - ys:fy1 - ys, fx0 - xs:fx1 - xs, None]
    src = large[fy0 - ys:fy1 - ys, fx0 - xs:fx1 - xs].astype(np.float32)
    dst = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    out = frame.copy()
    out[fy0:fy1, fx0:fx1] = np.clip(src * m + dst * (1.0 - m) + 0.5, 0, 255).astype(np.uint8)
    return out
