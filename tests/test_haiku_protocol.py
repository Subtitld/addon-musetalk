"""The Haiku build's protocol: spawned as the add-on is, and its request
handler with stand-ins for the models. Needs neither the models nor a network."""

import json
import os
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from musetalk_addon._common import ADDON_VERSION  # noqa: E402
from musetalk_haiku import __main__ as addon  # noqa: E402
from musetalk_haiku import models, pipeline  # noqa: E402


def _spawn(env_extra=None):
    env = dict(os.environ)
    env['SUBTITLD_FFMPEG_EXECUTABLE'] = sys.executable    # any existing file passes the check
    env.update(env_extra or {})
    return subprocess.Popen([sys.executable, '-m', 'musetalk_haiku'], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, bufsize=1, cwd=str(ROOT), env=env)


def _send(proc, frame):
    proc.stdin.write(json.dumps(frame) + '\n')
    proc.stdin.flush()


def _recv(proc):
    return json.loads(proc.stdout.readline())


def test_handshake_bad_params_and_shutdown(tmp_path):
    proc = _spawn({'SUBTITLD_ADDON_CACHE': str(tmp_path / 'cache')})
    try:
        hello = _recv(proc)
        assert hello == {'type': 'hello', 'protocol': 1, 'addon': 'musetalk', 'version': ADDON_VERSION,
                         'capabilities': [{'task': 'video.lipsync'}]}
        _send(proc, {'type': 'ready', 'protocol': 1})
        _send(proc, {'id': 'a', 'type': 'video.lipsync',
                     'params': {'audio_path': str(tmp_path / 'a.wav'), 'output_path': str(tmp_path / 'o.mp4')}})
        r = _recv(proc)
        assert r['id'] == 'a' and r['type'] == 'error' and r['code'] == 'bad_params'
        _send(proc, {'type': 'shutdown'})
        proc.stdin.close()
        assert proc.wait(timeout=10) == 0
        assert proc.stdout.read() == ''
    finally:
        if proc.poll() is None:
            proc.kill()


@pytest.fixture
def frames(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setattr(addon, 'send', sent.append)
    monkeypatch.setattr(addon, '_engine', None)
    monkeypatch.setattr(addon, '_engine_key', None)
    monkeypatch.setenv('SUBTITLD_ADDON_CACHE', str(tmp_path / 'cache'))
    monkeypatch.setenv('SUBTITLD_FFMPEG_EXECUTABLE', sys.executable)
    return sent


@pytest.fixture
def params(tmp_path):
    video, sound = tmp_path / 'in.mp4', tmp_path / 'in.wav'
    video.write_bytes(b'v')
    sound.write_bytes(b'a')
    return {'video_path': str(video), 'audio_path': str(sound), 'output_path': str(tmp_path / 'out.mp4'),
            'options': {'use_float16': False}}


def _terminal(sent):
    final = [f for f in sent if f['type'] in ('result', 'error')]
    assert len(final) == 1, sent
    values = [f['value'] for f in sent if f['type'] == 'progress']
    assert values == sorted(values) and all(0 <= v <= 1 for v in values)
    return final[0]


def test_result_with_stand_in_pipeline(frames, params, monkeypatch):
    calls = {}
    monkeypatch.setattr(models, 'ensure', lambda folder, fp16, progress, cancelled: calls.setdefault('fp16', fp16))
    monkeypatch.setattr(pipeline, 'Engine', lambda paths, fp16, threads: object())

    def run(engine, video, sound, output, ffmpeg, workdir, options, progress, is_cancelled):
        assert os.path.isdir(workdir)
        calls['workdir'] = workdir
        progress(0.5, 'half')
        Path(output).write_bytes(b'mp4')
        return {'frames': 3, 'source_frames': 2, 'fps': 25, 'timings': pipeline.Timings()}
    monkeypatch.setattr(pipeline, 'run', run)
    addon.handle('r1', params, lambda: False)
    final = _terminal(frames)
    assert final == {'id': 'r1', 'type': 'result', 'data': {'output_path': params['output_path']}}
    assert calls['fp16'] is False
    assert not os.path.exists(calls['workdir'])              # the job's folder is cleaned up


def test_engine_is_reused_for_the_same_precision(frames, params, monkeypatch):
    built = []
    monkeypatch.setattr(models, 'ensure', lambda *a: {})
    monkeypatch.setattr(pipeline, 'Engine', lambda paths, fp16, threads: built.append(fp16) or object())
    monkeypatch.setattr(pipeline, 'run', lambda *a, **k: {'frames': 1, 'source_frames': 1, 'fps': 25,
                                                          'timings': pipeline.Timings()})
    addon.handle('1', params, lambda: False)
    addon.handle('2', params, lambda: False)
    params['options']['use_float16'] = True
    addon.handle('3', params, lambda: False)
    assert built == [False, True]


def test_download_failure_is_network_unavailable(frames, params, monkeypatch):
    def offline(*a, **k):
        raise urllib.error.URLError('no route')
    monkeypatch.setattr(models.urllib.request, 'urlopen', offline)
    addon.handle('r', params, lambda: False)
    final = _terminal(frames)
    assert final['code'] == 'network_unavailable'
    assert not list((Path(os.environ['SUBTITLD_ADDON_CACHE']) / 'onnx').glob('*.part'))


@pytest.mark.parametrize('exc,code', [(pipeline.NoFace('no face'), 'bad_params'),
                                      (pipeline.Cancelled(), 'internal'),
                                      (MemoryError(), 'oom'),
                                      (RuntimeError('boom'), 'internal')])
def test_errors_map_to_protocol_codes(frames, params, monkeypatch, exc, code):
    monkeypatch.setattr(models, 'ensure', lambda *a: {})
    monkeypatch.setattr(pipeline, 'Engine', lambda *a: object())

    def run(*a, **k):
        raise exc
    monkeypatch.setattr(pipeline, 'run', run)
    addon.handle('r', params, lambda: False)
    assert _terminal(frames)['code'] == code


def test_model_list_is_pinned():
    for name, (repo, revision, size, sha256) in models.FILES.items():
        assert len(revision) == 40 and size > 0 and len(sha256) == 64
        assert models.url(name).startswith(f'https://huggingface.co/{repo}/resolve/{revision}/')
    assert set(models.needed(True)) & set(models.FP32) == set()
    assert 'unet.onnx.data' in models.needed(False)
