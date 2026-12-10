"""MuseTalk 1.5 lip-sync on numpy, ONNX Runtime and OpenCV.

The steps are upstream's scripts/inference.py (MuseTalk 1.5, main branch):

  sound -> Whisper features per video frame (audio.py)
  each source frame -> face box (face.py) -> crop to 256 -> VAE latents of the
      crop with its lower half blacked out, and of the whole crop (8 x 32 x 32)
  source frames played forwards then backwards, as long as the sound lasts
  each output frame -> UNet(latents, positional encoding(audio window)) ->
      VAE decode -> resized to the face box -> face-parsing blend (blend.py)
  frames + the sound -> video (media.py)

Every model takes one frame at a time (the ONNX exports have a fixed batch of
1), so the batch size is 1.
"""

import os
import time

import numpy as np

from musetalk_haiku import audio, blend, face, media
from musetalk_haiku import models as model_files


class Cancelled(Exception):
    pass


class NoFace(Exception):
    pass


STAGES = ('face_detect', 'vae_encode', 'whisper', 'unet', 'vae_decode', 'blend')


class Timings:
    """Seconds spent in each stage, and how many times it ran."""

    def __init__(self):
        self.seconds = {s: 0.0 for s in STAGES}
        self.counts = {s: 0 for s in STAGES}

    def add(self, stage, seconds, count=1):
        self.seconds[stage] += seconds
        self.counts[stage] += count

    def summary(self):
        parts = []
        for s in STAGES:
            n = self.counts[s]
            if n:
                parts.append(f'{s} {self.seconds[s]:.1f}s/{n} = {self.seconds[s] / n:.3f}s each')
        return ', '.join(parts)


def _session(path, threads):
    import onnxruntime

    opts = onnxruntime.SessionOptions()
    opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    if threads:
        opts.intra_op_num_threads = int(threads)
    return onnxruntime.InferenceSession(path, sess_options=opts, providers=['CPUExecutionProvider'])


class Engine:
    """The loaded models. Loading the UNet takes a while, so one engine serves
    every request that asks for the same precision and thread count."""

    def __init__(self, paths, fp16, threads=0):
        self.fp16 = fp16
        self.threads = threads
        suffix = '_fp16' if fp16 else ''
        self.detector = face.SCRFD(_session(paths['scrfd_2.5g.onnx'], threads))
        self.landmarker = face.FAN68(_session(paths['2dfan4.onnx'], threads))
        self.parser = _session(paths['face_parsing.onnx'], threads)
        self.pe = _session(paths['positional_encoding.onnx'], threads)
        self.whisper = _session(paths['whisper_encoder.onnx'], threads)
        self.vae_encoder = _session(paths[f'vae_encoder{suffix}.onnx'], threads)
        self.vae_decoder = _session(paths[f'vae_decoder{suffix}.onnx'], threads)
        self.unet = _session(paths[f'unet{suffix}.onnx'], threads)

    # ---- audio ---------------------------------------------------------
    def audio_features(self, wav, fps, pad_left=2, pad_right=2):
        """(frames, 50, 384) UNet audio prompts, positional encoding added."""
        steps = []
        for seg in audio.segments(wav):
            mel = audio.log_mel(seg)[None]
            steps.append(self.whisper.run(None, {'input_features': mel})[0][0])
        feats = np.concatenate(steps, axis=0)            # (1500 * pieces, 5, 384)
        windows = audio.frame_windows(feats, len(wav), fps, pad_left, pad_right)
        out = np.empty_like(windows)
        for i in range(0, len(windows), 64):
            out[i:i + 64] = self.pe.run(None, {'audio_features': windows[i:i + 64]})[0]
        return out

    # ---- faces ---------------------------------------------------------
    def latents(self, crop256_bgr):
        """upstream VAE.get_latents_for_unet: the crop's lower half blacked out
        (zeroed before the [-1, 1] normalisation, so -1), then the whole crop,
        each encoded; (8, 32, 32). The export gives the distribution's mean,
        already scaled by 0.18215."""
        import cv2

        x = cv2.cvtColor(crop256_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        masked = x.copy()
        masked[x.shape[0] // 2:] = 0.0
        out = []
        for img in (masked, x):
            t = ((img - 0.5) / 0.5).transpose(2, 0, 1)[None]
            out.append(self.vae_encoder.run(None, {'image': t})[0][0])
        return np.concatenate(out, axis=0)

    def parse_mask(self, frame, box, cheek_left=90, cheek_right=90):
        """blend.get_image's mask for this frame and face box, and its crop box."""
        cbox = blend.crop_box(box)
        large = blend.crop_padded(frame, cbox)
        logits = self.parser.run(None, {'image': blend.parse_input(large)})[0][0]
        parsing = logits.argmax(0)
        if not hasattr(self, '_kernels') or self._kernels[0] != (cheek_left, cheek_right):
            self._kernels = ((cheek_left, cheek_right), blend.jaw_kernel(),
                             blend.cheek_mask(cheek_left, cheek_right))
        mask = blend.jaw_mask(parsing, self._kernels[1], self._kernels[2])
        return blend.blend_mask(mask, box, cbox), cbox

    # ---- generation ----------------------------------------------------
    def generate(self, latents, audio_prompt):
        """One frame: the UNet's prediction decoded to a 256 x 256 BGR uint8 face."""
        pred = self.unet.run(None, {'input_latents': latents[None],
                                    'audio_prompts': audio_prompt[None]})[0]
        return pred

    def decode(self, pred):
        img = self.vae_decoder.run(None, {'latents': pred})[0][0]
        img = np.clip(img / 2 + 0.5, 0, 1).transpose(1, 2, 0)
        return (img * 255).round().astype(np.uint8)[..., ::-1]


def run(engine, video_path, audio_path, output_path, ffmpeg, workdir, options=None,
        progress=lambda value, message: None, is_cancelled=lambda: False, timings=None):
    """The whole lip-sync. `progress` gets 0..1 of this function's own work."""
    import cv2

    options = options or {}
    timings = timings if timings is not None else Timings()
    extra_margin = int(options.get('extra_margin', 10))
    fps = int(round(float(options.get('fps') or 0))) or None
    cheek_left = int(options.get('left_cheek_width', 90))
    cheek_right = int(options.get('right_cheek_width', 90))
    det_thresh = float(options.get('det_thresh', 0.5))
    pad_left = int(options.get('audio_padding_length_left', 2))
    pad_right = int(options.get('audio_padding_length_right', 2))

    def check():
        if is_cancelled():
            raise Cancelled()

    # ---- sound -> per-frame audio prompts -------------------------------
    progress(0.0, 'Reading the audio')
    wav_path = os.path.join(workdir, 'audio16k.wav')
    media.decode_audio(ffmpeg, audio_path, wav_path)
    wav = audio.read_wav_16k_mono(wav_path)
    image_input = media.is_image(video_path)
    if fps is None:
        fps = 25 if image_input else int(round(media.probe_fps(ffmpeg, video_path) or 25))
    n_out = audio.frame_count(len(wav), fps)
    if n_out < 1:
        raise ValueError('the audio is shorter than one video frame')
    check()
    t = time.perf_counter()
    prompts = engine.audio_features(wav, fps, pad_left, pad_right)
    timings.add('whisper', time.perf_counter() - t, n_out)
    n_out = min(n_out, len(prompts))

    # ---- source frames -> boxes + latents --------------------------------
    progress(0.03, 'Reading the video')
    if image_input:
        sources = [video_path]
    else:
        sources = media.extract_frames(ffmpeg, video_path, os.path.join(workdir, 'in'), fps, n_out)
    if not sources:
        raise ValueError('no frames could be read from the video')
    finder = face.FaceBoxes(engine.detector, engine.landmarker, det_thresh)
    boxes, latents = [], []
    for i, path in enumerate(sources):
        check()
        frame = cv2.imread(path)
        if frame is None:
            raise ValueError(f'could not read frame {path}')
        t = time.perf_counter()
        box = finder.box(frame, 0)    # MuseTalk 1.5 always uses bbox_shift 0
        timings.add('face_detect', time.perf_counter() - t)
        if box == face.NO_FACE:
            boxes.append(None)
            latents.append(None)
        else:
            x1, y1, x2, y2 = box
            y2 = min(y2 + extra_margin, frame.shape[0])
            boxes.append((x1, y1, x2, y2))
            crop = cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
            t = time.perf_counter()
            latents.append(engine.latents(crop))
            timings.add('vae_encode', time.perf_counter() - t, 2)
        progress(0.05 + 0.15 * (i + 1) / len(sources), 'Finding the face')
    if all(b is None for b in boxes):
        raise NoFace('no face was found in the video')

    # ---- generation + blend ------------------------------------------------
    n_src = len(sources)
    cycle = list(range(n_src)) + list(range(n_src))[::-1]
    out_dir = os.path.join(workdir, 'out')
    os.makedirs(out_dir, exist_ok=True)
    masks = {}
    cached_frame = (None, None)
    for i in range(n_out):
        check()
        idx = cycle[i % len(cycle)]
        if cached_frame[0] != idx:
            cached_frame = (idx, cv2.imread(sources[idx]))
        frame = cached_frame[1]
        box = boxes[idx]
        if box is not None:
            t = time.perf_counter()
            pred = engine.generate(latents[idx], prompts[i])
            timings.add('unet', time.perf_counter() - t)
            t = time.perf_counter()
            face_img = engine.decode(pred)
            timings.add('vae_decode', time.perf_counter() - t)
            t = time.perf_counter()
            x1, y1, x2, y2 = box
            face_img = cv2.resize(face_img, (x2 - x1, y2 - y1))
            if idx not in masks:
                masks[idx] = engine.parse_mask(frame, box, cheek_left, cheek_right)
            mask, cbox = masks[idx]
            frame = blend.paste(frame, face_img, box, cbox, mask)
            timings.add('blend', time.perf_counter() - t)
        cv2.imwrite(os.path.join(out_dir, f'{i:08d}.png'), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        progress(0.2 + 0.75 * (i + 1) / n_out, 'Generating lip-synced frames')

    # ---- encode -------------------------------------------------------------
    check()
    progress(0.96, 'Encoding the video')
    out_parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_parent, exist_ok=True)
    media.encode(ffmpeg, os.path.join(out_dir, '%08d.png'), fps, audio_path, output_path)
    if not (os.path.isfile(output_path) and os.path.getsize(output_path) > 0):
        raise media.FfmpegError('ffmpeg wrote no output file')
    progress(1.0, 'Done')
    return {'frames': n_out, 'source_frames': n_src, 'fps': fps, 'timings': timings}
