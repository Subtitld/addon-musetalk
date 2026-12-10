"""The Haiku build's audio features (musetalk_haiku/audio.py) against what
upstream MuseTalk computes with transformers and torch."""

import json
import math
import sys
import wave
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from musetalk_haiku import audio  # noqa: E402

FIXTURE = json.loads((ROOT / 'tests' / 'fixtures' / 'whisper_logmel.json').read_text())


def signal():
    """1.5 s of a chirp over noise (tests/fixtures/whisper_logmel.json was made from it)."""
    sr = 16000
    t = np.arange(int(1.5 * sr)) / sr
    rng = np.random.default_rng(0)
    y = 0.3 * np.sin(2 * np.pi * (200 + 900 * t) * t) + 0.05 * rng.standard_normal(t.size)
    return y.astype(np.float32)


def test_log_mel_matches_transformers():
    mel = audio.log_mel(signal())
    assert list(mel.shape) == FIXTURE['shape'] == [80, 3000]
    assert mel.dtype == np.float32
    for col, values in zip(FIXTURE['columns'], FIXTURE['values']):
        np.testing.assert_allclose(mel[:, col], values, atol=2e-5)


def test_mel_filters_are_slaney_triangles():
    f = audio.mel_filters()
    assert f.shape == (80, 201)
    assert (f >= 0).all()
    # Each triangle peaks once and its area is normalised (Slaney): the peaks
    # fall as the bands widen.
    peaks = f.max(axis=1)
    assert peaks[0] > peaks[-1]
    assert (np.argmax(f, axis=1)[1:] >= np.argmax(f, axis=1)[:-1]).all()


def test_log_mel_of_silence_is_flat():
    mel = audio.log_mel(np.zeros(16000, dtype=np.float32))
    np.testing.assert_allclose(mel, (-10.0 + 4.0) / 4.0)


def _upstream_chunks(feats, librosa_length, fps=25, left=2, right=2):
    """musetalk/utils/audio_processor.py get_whisper_chunk after the encoder,
    transcribed line by line from torch to numpy (feats: (1, T, 5, 384))."""
    audio_feature_length_per_frame = 2 * (left + right + 1)
    sr, audio_fps = 16000, 50
    fps = int(fps)
    whisper_idx_multiplier = audio_fps / fps
    num_frames = math.floor((librosa_length / sr) * fps)
    actual_length = math.floor((librosa_length / sr) * audio_fps)
    feats = feats[:, :actual_length, ...]
    padding_nums = math.ceil(whisper_idx_multiplier)
    feats = np.concatenate([np.zeros_like(feats[:, :padding_nums * left]), feats,
                            np.zeros_like(feats[:, :padding_nums * 3 * right])], 1)
    prompts = []
    for frame_index in range(num_frames):
        audio_index = math.floor(frame_index * whisper_idx_multiplier)
        clip = feats[:, audio_index:audio_index + audio_feature_length_per_frame]
        assert clip.shape[1] == audio_feature_length_per_frame
        prompts.append(clip)
    prompts = np.concatenate(prompts, axis=0)               # T, 10, 5, 384
    return prompts.reshape(prompts.shape[0], -1, prompts.shape[-1])   # b (c h) w


@pytest.mark.parametrize('seconds,fps', [(1.0, 25), (2.37, 25), (3.1, 30), (31.5, 25)])
def test_frame_windows_match_upstream(seconds, fps):
    n = int(seconds * 16000)
    pieces = len(audio.segments(np.zeros(n)))
    rng = np.random.default_rng(1)
    feats = rng.standard_normal((1, 1500 * pieces, 5, 8)).astype(np.float32)
    ours = audio.frame_windows(feats[0], n, fps)
    ref = _upstream_chunks(feats, n, fps)
    assert ours.shape == ref.shape == (audio.frame_count(n, fps), 50, 8)
    np.testing.assert_array_equal(ours, ref)


def test_segments_are_30_seconds():
    pieces = audio.segments(np.zeros(16000 * 65))
    assert [len(p) for p in pieces] == [480000, 480000, 80000]
    assert len(audio.segments(np.zeros(0))) == 1


def test_read_wav(tmp_path):
    path = tmp_path / 'a.wav'
    samples = np.array([0, 16384, -32768, 32767], dtype='<i2')
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(samples.tobytes())
    np.testing.assert_allclose(audio.read_wav_16k_mono(str(path)), [0, 0.5, -1, 32767 / 32768])
