"""Speech -> MuseTalk's per-frame audio features, in numpy.

Upstream MuseTalk (musetalk/utils/audio_processor.py) loads the sound with
librosa at 16 kHz, cuts it into 30 s pieces, turns each into Whisper's log-mel
spectrogram with transformers' WhisperFeatureExtractor, runs Whisper-tiny's
encoder on it keeping every hidden state (the embedding and the 4 layers: 5 x
384 per 20 ms step), and gives each video frame a window of 10 steps around
it. The add-on does the same with ffmpeg for the decoding (see ffmpeg.py), the
mel spectrogram here in numpy, and the encoder as an ONNX model whose output
is the stacked hidden states already.

tests/test_audio.py checks the mel spectrogram against what transformers gives.
"""

import math

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 400
HOP = 160
N_MELS = 80
CHUNK_SECONDS = 30
CHUNK_SAMPLES = CHUNK_SECONDS * SAMPLE_RATE      # 480000
CHUNK_FRAMES = CHUNK_SAMPLES // HOP               # 3000 mel frames
AUDIO_FPS = 50                                    # encoder steps per second

_MEL_FILTERS = None


def read_wav_16k_mono(path):
    """The samples of the 16-bit mono WAV ffmpeg wrote, as float32 in [-1, 1)
    (what librosa.load gives for it)."""
    import wave

    with wave.open(path, 'rb') as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1 or w.getframerate() != SAMPLE_RATE:
            raise ValueError('expected a 16-bit mono 16 kHz WAV')
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, '<i2').astype(np.float32) / 32768.0


def _hz_to_mel(f):
    """Slaney's mel scale (librosa's and transformers' "slaney")."""
    f = np.asanyarray(f, dtype=np.float64)
    f_sp, min_log_hz, logstep = 200.0 / 3, 1000.0, np.log(6.4) / 27.0
    return np.where(f >= min_log_hz,
                    min_log_hz / f_sp + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep,
                    f / f_sp)


def _mel_to_hz(m):
    m = np.asanyarray(m, dtype=np.float64)
    f_sp, min_log_hz, logstep = 200.0 / 3, 1000.0, np.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_filters(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=0.0, fmax=8000.0):
    """Whisper's filter bank: triangles on Slaney's mel scale, Slaney-normalised,
    shape (n_mels, 1 + n_fft // 2)."""
    fftfreqs = np.linspace(0, sr // 2, 1 + n_fft // 2)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
    return weights


def log_mel(segment):
    """WhisperFeatureExtractor()(segment).input_features[0] for at most 30 s of
    16 kHz sound: zero-padded to 30 s, a centred STFT (reflect padding, periodic
    Hann window of 400, hop 160), power, 80 mel bands, log10, the floor 8 below
    the peak, scaled by (x + 4) / 4. Shape (80, 3000), float32."""
    global _MEL_FILTERS
    if _MEL_FILTERS is None:
        _MEL_FILTERS = mel_filters()
    y = np.zeros(CHUNK_SAMPLES, dtype=np.float64)
    seg = np.asarray(segment, dtype=np.float64)[:CHUNK_SAMPLES]
    y[:len(seg)] = seg
    y = np.pad(y, N_FFT // 2, mode='reflect')
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
    frames = 1 + (len(y) - N_FFT) // HOP
    out = np.empty((N_MELS, frames), dtype=np.float64)
    # In blocks, so the (frames x 400) matrix never holds all 30 s at once.
    step = 500
    for start in range(0, frames, step):
        stop = min(frames, start + step)
        index = np.arange(N_FFT)[None, :] + HOP * np.arange(start, stop)[:, None]
        spec = np.abs(np.fft.rfft(y[index] * window, n=N_FFT, axis=1)) ** 2
        out[:, start:stop] = _MEL_FILTERS @ spec.T
    spec = np.log10(np.maximum(out, 1e-10))[:, :-1]
    spec = np.maximum(spec, spec.max() - 8.0)
    return ((spec + 4.0) / 4.0).astype(np.float32)


def segments(wav):
    """The 30 s pieces upstream cuts the sound into (the last may be shorter)."""
    return [wav[i:i + CHUNK_SAMPLES] for i in range(0, max(1, len(wav)), CHUNK_SAMPLES)]


def frame_count(n_samples, fps):
    """How many video frames the sound makes: floor(seconds * fps)."""
    return int(math.floor(n_samples / SAMPLE_RATE * int(fps)))


def frame_windows(features, n_samples, fps=25, pad_left=2, pad_right=2):
    """Upstream's get_whisper_chunk after the encoder: `features` is every
    encoder step of the sound, (steps, layers, 384) with the 30 s pieces one
    after the other. Returns (frames, 10 * layers, 384) float32: for each video
    frame, the 2 * (pad_left + 1 + pad_right) steps from its own step minus
    pad_left frames' worth, zeros outside the sound."""
    fps = int(fps)
    per_frame = 2 * (pad_left + pad_right + 1)
    multiplier = AUDIO_FPS / fps
    num_frames = frame_count(n_samples, fps)
    actual = int(math.floor(n_samples / SAMPLE_RATE * AUDIO_FPS))
    feats = np.asarray(features, dtype=np.float32)[:actual]
    pad = math.ceil(multiplier)
    zeros = np.zeros((1,) + feats.shape[1:], dtype=np.float32)
    feats = np.concatenate([np.repeat(zeros, pad * pad_left, axis=0), feats,
                            np.repeat(zeros, pad * 3 * pad_right, axis=0)], axis=0)
    out = np.empty((num_frames, per_frame * feats.shape[1], feats.shape[2]), dtype=np.float32)
    for i in range(num_frames):
        start = int(math.floor(i * multiplier))
        clip = feats[start:start + per_frame]
        if clip.shape[0] != per_frame:   # upstream asserts; it cannot happen with the padding above
            raise ValueError('audio window out of range')
        out[i] = clip.reshape(-1, feats.shape[2])
    return out
