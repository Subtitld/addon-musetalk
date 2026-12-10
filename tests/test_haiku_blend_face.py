"""The Haiku build's face box rule and blend (musetalk_haiku/face.py, blend.py)
against upstream MuseTalk's, with stand-ins for the ONNX models."""

import sys
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')
cv2 = pytest.importorskip('cv2')

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from musetalk_haiku import blend, face  # noqa: E402


# ---------------------------------------------------------------------------
# face.py
# ---------------------------------------------------------------------------
def _landmarks(x0=100, y0=100, w=200, h=240, nose_y=None):
    """68 points: a jaw line from (x0, y0) round to (x0 + w, y0) through the
    chin at y0 + h, and point 29 (the nose) at nose_y."""
    pts = np.zeros((68, 2))
    t = np.linspace(0, np.pi, 17)
    pts[:17, 0] = x0 + w / 2 - np.cos(t) * w / 2
    pts[:17, 1] = y0 + np.sin(t) * h
    pts[17:, 0] = x0 + w / 2
    pts[17:, 1] = y0 + h / 2
    pts[29, 1] = nose_y if nose_y is not None else y0 + h / 2
    return pts


def test_upstream_box_rule():
    pts = _landmarks(nose_y=200)
    # x from the extreme points; y2 the chin (340); y1 = 200 - (340 - 200) = 60
    assert face.upstream_box(pts, (0, 0, 1, 1)) == (100, 60, 300, 340)
    # bbox_shift moves the nose reference down: y1 = 210 - (340 - 210) = 80
    assert face.upstream_box(pts, (0, 0, 1, 1), bbox_shift=10) == (100, 80, 300, 340)


def test_upstream_box_clamps_top_and_falls_back():
    pts = _landmarks(y0=10, nose_y=150)       # 150 - (250 - 150) = 50 ... still >= 0
    assert face.upstream_box(pts, (0, 0, 1, 1))[1] == 50
    pts = _landmarks(y0=10, nose_y=200)       # 200 - 50 = 150 > 0; push it further
    pts[29, 1] = 240
    assert face.upstream_box(pts, (0, 0, 1, 1))[1] == 240 - (250 - 240)
    pts = _landmarks(x0=-5)                    # x1 < 0 -> the detector's box
    assert face.upstream_box(pts, (1, 2, 3, 4)) == (1, 2, 3, 4)


def test_nms_keeps_best_of_overlaps():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7])
    assert face.nms(boxes, scores, 0.4) == [0, 2]


class _FakeSession:
    def __init__(self, inputs, outputs, fn):
        self._inputs = [type('I', (), {'name': n}) for n in inputs]
        self._outputs = [type('O', (), {'name': n}) for n in outputs]
        self.fn = fn
        self.calls = []

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def run(self, names, feeds):
        self.calls.append(feeds)
        return self.fn(feeds)


def test_fan68_maps_points_back_to_the_image():
    # The fake network puts every point at heat-map (32, 16): crop pixel (128, 64).
    def fn(feeds):
        pts = np.zeros((1, 68, 3), dtype=np.float32)
        pts[0, :, 0], pts[0, :, 1], pts[0, :, 2] = 32, 16, 1
        return pts, np.full((1, 68, 64, 64), 0.5, dtype=np.float32)
    fan = face.FAN68(_FakeSession(['input'], ['landmarks', 'heatmaps'], fn))
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    box = (100, 100, 295, 295)                 # 195 pixels: scale 1
    pts, conf = fan.landmarks(img, box)
    # scale 1, translation (256 - 395) / 2 = -69.5: crop (128, 64) is image (197.5, 133.5)
    np.testing.assert_allclose(pts[0], [197.5, 133.5])
    assert conf == pytest.approx(0.5)
    x = fan.session.calls[0]['input']
    assert x.shape == (1, 3, 256, 256) and x.dtype == np.float32


def test_scrfd_decodes_one_face():
    # One confident anchor at stride 8, cell (10, 5), first anchor: centre (40, 80).
    def fn(feeds):
        outs = []
        for stride in (8, 16, 32):
            n = (640 // stride) ** 2 * 2
            outs.append(np.zeros((n, 1), dtype=np.float32))
        for stride in (8, 16, 32):
            outs.append(np.ones(((640 // stride) ** 2 * 2, 4), dtype=np.float32))
        for stride in (8, 16, 32):
            outs.append(np.zeros(((640 // stride) ** 2 * 2, 10), dtype=np.float32))
        k = (10 * 80 + 5) * 2
        outs[0][k] = 0.9
        outs[3][k] = [2, 3, 4, 5]               # distances, times the stride 8
        return outs
    det = face.SCRFD(_FakeSession(['input'], [str(i) for i in range(9)], fn))
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    found = det.detect(img, 0.5)
    assert len(found) == 1
    box, score, kps = found[0]
    np.testing.assert_allclose(box, [40 - 16, 80 - 24, 40 + 32, 80 + 40])
    assert score == pytest.approx(0.9)
    np.testing.assert_allclose(kps, [[40, 80]] * 5)


# ---------------------------------------------------------------------------
# blend.py
# ---------------------------------------------------------------------------
def _upstream_kernel():
    """FaceParsing.__init__'s kernel, as upstream writes it."""
    cone_height = 21
    tail_height = 12
    total_size = cone_height + tail_height
    kernel = np.zeros((total_size, total_size), dtype=np.uint8)
    center_x = total_size // 2
    for row in range(cone_height):
        if row < cone_height // 2:
            continue
        width = int(2 * (row - cone_height // 2) + 1)
        start = int(center_x - (width // 2))
        end = int(center_x + (width // 2) + 1)
        kernel[row, start:end] = 1
    base_width = int(kernel[cone_height - 1].sum())
    for row in range(cone_height, total_size):
        start = max(0, int(center_x - (base_width // 2)))
        end = min(total_size, int(center_x + (base_width // 2) + 1))
        kernel[row, start:end] = 1
    return kernel


def _upstream_jaw(parsing, left=90, right=90):
    """FaceParsing.__call__ mode "jaw" after the network, as upstream writes it."""
    kernel = _upstream_kernel()
    cheek_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 3))
    cheek_mask = np.zeros((512, 512), dtype=np.uint8)
    center = 512 // 2
    cv2.rectangle(cheek_mask, (0, 0), (center - left, 512), 255, -1)
    cv2.rectangle(cheek_mask, (center + right, 0), (512, 512), 255, -1)
    parsing = parsing.copy()
    face_region = np.isin(parsing, [1]) * 255
    face_region = face_region.astype(np.uint8)
    original_dilated = cv2.dilate(face_region, kernel, iterations=1)
    eroded = cv2.erode(original_dilated, cheek_kernel, iterations=2)
    face_region = cv2.bitwise_and(eroded, cheek_mask)
    face_region = cv2.bitwise_or(face_region, cv2.bitwise_and(original_dilated, ~cheek_mask))
    parsing[(face_region == 255) & (~np.isin(parsing, [10]))] = 255
    parsing[np.isin(parsing, [11, 12, 13])] = 255
    parsing[np.where(parsing != 255)] = 0
    return parsing.astype(np.uint8)


def test_jaw_kernel_matches_upstream():
    np.testing.assert_array_equal(blend.jaw_kernel(), _upstream_kernel())


def test_jaw_mask_matches_upstream():
    rng = np.random.default_rng(3)
    # Blobs of labels, like a parse: skin in the middle, a nose, lips, hair.
    parsing = np.zeros((512, 512), dtype=np.int64)
    parsing[100:450, 120:400] = 1
    parsing[200:300, 230:290] = 10
    parsing[330:370, 210:310] = 12
    parsing[370:400, 210:310] = 13
    parsing[0:100] = 17
    parsing[rng.random((512, 512)) < 0.01] = 11
    ours = blend.jaw_mask(parsing, blend.jaw_kernel(), blend.cheek_mask(90, 90))
    np.testing.assert_array_equal(ours, _upstream_jaw(parsing))


def test_crop_box_and_padded_crop():
    assert blend.crop_box((100, 60, 300, 350)) == [200 - 217, 205 - 217, 200 + 217, 205 + 217]
    img = np.arange(5 * 6 * 3, dtype=np.uint8).reshape(5, 6, 3)
    out = blend.crop_padded(img, (-2, -1, 3, 2))
    assert out.shape == (3, 5, 3)
    assert (out[0] == 0).all() and (out[:, :2] == 0).all()
    np.testing.assert_array_equal(out[1:, 2:], img[0:2, 0:3])


def test_blend_mask_is_kept_in_the_lower_face_box():
    box = (100, 60, 300, 350)
    cbox = blend.crop_box(box)
    full = np.full((512, 512), 255, dtype=np.uint8)
    m = blend.blend_mask(full, box, cbox)
    side = cbox[2] - cbox[0]
    assert m.shape == (side, side) and m.dtype == np.float32
    top = int(side * 0.5)
    k = int(0.05 * side // 2 * 2) + 1
    assert (m[:top - k] == 0).all()                       # upper half stays the original
    assert m[top + k, box[0] - cbox[0] + k + 1] == pytest.approx(1.0)
    assert (m[:, :box[0] - cbox[0] - k] == 0).all()       # left of the face box
    assert (m[box[3] - cbox[1] + k:] == 0).all()          # below the face box


def test_paste_follows_the_mask_and_clips_at_the_edges():
    frame = np.full((100, 120, 3), 10, dtype=np.uint8)
    box = (-10, 50, 30, 110)                              # off the left and bottom edges
    cbox = [box[0], box[1], box[2], box[3]]
    face_img = np.full((60, 40, 3), 200, dtype=np.uint8)
    mask = np.zeros((60, 40), dtype=np.float32)
    mask[:, 20:] = 1.0
    mask[:, 15] = 0.5
    out = blend.paste(frame, face_img, box, cbox, mask)
    assert out is not frame and (frame == 10).all()
    assert (out[50:, 10:30] == 200).all()                 # mask 1 -> the face
    assert (out[50:, 0:5] == 10).all()                    # mask 0 -> the frame
    assert (out[50:, 5] == 105).all()                     # half and half, rounded
    assert (out[:50] == 10).all()
