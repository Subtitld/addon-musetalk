"""Where the face is, and the box MuseTalk crops around it.

Upstream MuseTalk (musetalk/utils/preprocessing.py) finds the face with
face_alignment's S3FD detector and the 68 face points with DWPose (mmpose),
then crops from the leftmost to the rightmost point, down to the lowest (the
chin), and up from the nose (point 29) by as much again as the chin lies below
it. The add-on finds the face with InsightFace's SCRFD-2.5G and the same 68
points (the iBUG layout) with 2DFAN4, the network face_alignment itself uses
for them, both as ONNX models; the box rule is upstream's, unchanged.
"""

import numpy as np

# The box upstream puts in place of a frame with no face.
NO_FACE = (0, 0, 0, 0)


class SCRFD:
    """InsightFace's SCRFD face detector, its post-processing in numpy."""

    def __init__(self, session, input_size=(640, 640)):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.output_names = [o.name for o in session.get_outputs()]
        self.input_size = input_size
        self.nms_thresh = 0.4
        self._centers = {}
        n = len(self.output_names)
        if n in (6, 9):
            self.fmc, self.strides, self.anchors = 3, (8, 16, 32), 2
        elif n in (10, 15):
            self.fmc, self.strides, self.anchors = 5, (8, 16, 32, 64, 128), 1
        else:
            raise ValueError(f'unexpected SCRFD outputs: {n}')
        self.use_kps = n in (9, 15)

    def _anchor_centers(self, height, width, stride):
        key = (height, width, stride)
        if key not in self._centers:
            centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            centers = (centers * stride).reshape((-1, 2))
            if self.anchors > 1:
                centers = np.stack([centers] * self.anchors, axis=1).reshape((-1, 2))
            self._centers[key] = centers
        return self._centers[key]

    def detect(self, img, thresh=0.5):
        """Faces in a BGR image: a list of (box[4], score, kps[5, 2] or None),
        best score first, boxes as floats in image pixels."""
        import cv2

        w_in, h_in = self.input_size
        ratio = img.shape[0] / img.shape[1]
        if ratio > h_in / w_in:
            new_h, new_w = h_in, int(h_in / ratio)
        else:
            new_w, new_h = w_in, int(w_in * ratio)
        scale = new_h / img.shape[0]
        canvas = np.zeros((h_in, w_in, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(img, (new_w, new_h))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128, (w_in, h_in), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.session.run(self.output_names, {self.input_name: blob})

        scores, boxes, kpss = [], [], []
        for idx, stride in enumerate(self.strides):
            score = outs[idx].reshape(-1)
            dist = outs[idx + self.fmc] * stride
            centers = self._anchor_centers(h_in // stride, w_in // stride, stride)
            keep = np.where(score >= thresh)[0]
            box = np.stack([centers[:, 0] - dist[:, 0], centers[:, 1] - dist[:, 1],
                            centers[:, 0] + dist[:, 2], centers[:, 1] + dist[:, 3]], axis=-1)
            scores.append(score[keep])
            boxes.append(box[keep])
            if self.use_kps:
                kd = outs[idx + 2 * self.fmc] * stride
                kps = np.empty((kd.shape[0], 5, 2), dtype=np.float32)
                kps[:, :, 0] = centers[:, 0:1] + kd[:, 0::2]
                kps[:, :, 1] = centers[:, 1:2] + kd[:, 1::2]
                kpss.append(kps[keep])
        score = np.concatenate(scores)
        if score.size == 0:
            return []
        box = np.concatenate(boxes) / scale
        kps = np.concatenate(kpss) / scale if self.use_kps else None
        order = score.argsort()[::-1]
        keep = nms(box[order], score[order], self.nms_thresh)
        found = []
        for i in order[keep]:
            found.append((box[i], float(score[i]), None if kps is None else kps[i]))
        return found


def nms(boxes, scores, thresh):
    """Indices (into the score-sorted arrays) that survive non-maximum suppression."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.arange(len(scores))
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


class FAN68:
    """2DFAN4: the 68 iBUG face points in a face box (FaceFusion's ONNX export
    of face_alignment's network). The face is scaled so its box's longer side
    is 195 of the network's 256 pixels, centred; the network gives points on
    its 64-pixel heat maps."""

    SIZE = 256

    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def landmarks(self, img, box):
        """(68, 2) float points in image pixels, and the mean heat-map peak (0..1)."""
        import cv2

        box = np.asarray(box, dtype=np.float64)
        scale = 195.0 / max(1.0, float((box[2:] - box[:2]).max()))
        tx, ty = (self.SIZE - (box[2:] + box[:2]) * scale) * 0.5
        matrix = np.array([[scale, 0, tx], [0, scale, ty]], dtype=np.float64)
        crop = cv2.warpAffine(img, matrix, (self.SIZE, self.SIZE))
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        x = crop.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        points, heatmaps = self.session.run(None, {self.input_name: x})
        pts = points[0, :, :2].astype(np.float64) / 64.0 * self.SIZE
        inv = cv2.invertAffineTransform(matrix)
        pts = pts @ inv[:, :2].T + inv[:, 2]
        confidence = float(np.mean(np.amax(heatmaps[0], axis=(1, 2))))
        return pts, confidence


def upstream_box(landmarks68, detector_box, bbox_shift=0):
    """Upstream's get_landmark_and_bbox for one face: the crop (x1, y1, x2, y2)
    in ints from the 68 points (truncated to ints first, as upstream does), or
    the detector's box when that crop is empty or starts left of the image."""
    lm = np.asarray(landmarks68).astype(np.int32)
    half_face_y = int(lm[29, 1]) + int(bbox_shift)
    half_face_dist = int(lm[:, 1].max()) - half_face_y
    upper_bond = max(0, half_face_y - half_face_dist)
    x1, y1, x2, y2 = int(lm[:, 0].min()), int(upper_bond), int(lm[:, 0].max()), int(lm[:, 1].max())
    if y2 - y1 <= 0 or x2 - x1 <= 0 or x1 < 0:
        return tuple(int(v) for v in detector_box)
    return (x1, y1, x2, y2)


class FaceBoxes:
    """Frame -> upstream's crop box, with SCRFD then 2DFAN4."""

    def __init__(self, detector, landmarker, det_thresh=0.5):
        self.detector = detector
        self.landmarker = landmarker
        self.det_thresh = det_thresh

    def box(self, img, bbox_shift=0):
        faces = self.detector.detect(img, self.det_thresh)
        if not faces:
            return NO_FACE
        # The largest face: the one talking, in a talking-head shot.
        box, _, _ = max(faces, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
        h, w = img.shape[:2]
        det = (max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3])))
        points, _ = self.landmarker.landmarks(img, box)
        x1, y1, x2, y2 = upstream_box(points, det, bbox_shift)
        return (max(0, x1), max(0, y1), min(w, x2), min(h, y2))
