#!/usr/bin/env python3
"""MuseTalk lip-sync without PyTorch: the Haiku build of the add-on.

Speaks the same protocol as musetalk_addon (task ``video.lipsync``): the
hello, then for each request progress frames and a result
{"output_path": ...} or an error. It needs only numpy, ONNX Runtime and
OpenCV (Haiku packages), runs on the CPU, and downloads its ONNX models into
the add-on cache on first use (models.py).

stdout carries only protocol frames; stderr is free-form logging. numpy, ONNX
Runtime and OpenCV are imported only when a request runs, so the handshake and
the parameter checks work without them.
"""

import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import traceback

from musetalk_addon._common import (
    ADDON_ID,
    ADDON_VERSION,
    PROTOCOL_VERSION,
    _AddonError,
    _BadParams,
    cache_root,
    log,
    resolve_ffmpeg,
    send,
    validate_params,
)

# The fp16 exports keep float32 inputs and outputs, so the choice is only the
# weights' precision inside. On the CPU fp32 is the default (see README.md for
# the measurements); "use_float16": true picks the fp16 models.
DEFAULT_FP16 = False

_engine = None
_engine_key = None


def _as_bool(value, default):
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(value)


def _error(req_id, code, message):
    send({'id': req_id, 'type': 'error', 'code': code, 'message': message})


def handle(req_id, params, is_cancelled):
    """One video.lipsync request, answered with a result or an error frame."""
    def progress(value, message=''):
        send({'id': req_id, 'type': 'progress',
              'value': max(0.0, min(1.0, round(float(value), 4))), 'message': message})

    try:
        validate_params(params)
    except _AddonError as exc:
        _error(req_id, exc.code, str(exc))
        return

    options = params.get('options') or {}
    fp16 = _as_bool(options.get('use_float16'), DEFAULT_FP16)
    threads = int(options.get('threads') or 0)
    workdir = None
    try:
        from musetalk_haiku import models, pipeline

        progress(0.0, 'Preparing models')
        folder = os.path.join(cache_root(), 'onnx')
        paths = models.ensure(folder, fp16, lambda f, m: progress(0.15 * f, m), is_cancelled)

        global _engine, _engine_key
        if _engine_key != (fp16, threads):
            progress(0.15, 'Loading models')
            _engine = None
            t = time.perf_counter()
            _engine = pipeline.Engine(paths, fp16, threads)
            _engine_key = (fp16, threads)
            log(f'models loaded in {time.perf_counter() - t:.1f}s (fp16={fp16})')

        workdir = tempfile.mkdtemp(prefix='musetalk_', dir=os.environ.get('SUBTITLD_TEMP_DIR') or None)
        result = pipeline.run(_engine, params['video_path'], params['audio_path'], params['output_path'],
                              resolve_ffmpeg(), workdir, options,
                              lambda v, m: progress(0.2 + 0.8 * v, m), is_cancelled)
        log(f"{result['frames']} frames from {result['source_frames']} source frames at {result['fps']} fps: "
            + result['timings'].summary())
        send({'id': req_id, 'type': 'result', 'data': {'output_path': params['output_path']}})
    except KeyboardInterrupt:      # a cancel during the download
        _error(req_id, 'internal', 'cancelled by host')
    except Exception as exc:  # noqa: BLE001
        from musetalk_haiku import models, pipeline
        from musetalk_haiku.media import FfmpegError

        if isinstance(exc, pipeline.Cancelled):
            _error(req_id, 'internal', 'cancelled by host')
        elif isinstance(exc, models.DownloadError):
            _error(req_id, 'network_unavailable' if exc.network else 'model_missing', str(exc))
        elif isinstance(exc, (pipeline.NoFace, ValueError, _BadParams)):
            _error(req_id, 'bad_params', str(exc))
        elif isinstance(exc, MemoryError):
            _error(req_id, 'oom', 'out of memory')
        elif isinstance(exc, FfmpegError):
            _error(req_id, 'internal', str(exc))
        else:
            log('lip-sync failed:\n' + traceback.format_exc())
            _error(req_id, 'internal', repr(exc))
    finally:
        if workdir:
            shutil.rmtree(workdir, ignore_errors=True)


class _Inbox:
    """stdin read on its own thread, so a cancel or shutdown lands while a
    request runs on the main thread."""

    def __init__(self):
        self.requests = queue.Queue()
        self.cancelled = set()
        self.lock = threading.Lock()
        self.shutdown = threading.Event()

    def read(self):
        import json

        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    frame = json.loads(line)
                except ValueError:
                    continue
                kind = frame.get('type')
                if kind == 'ready':
                    log('handshake complete')
                elif kind == 'cancel':
                    if frame.get('target'):
                        with self.lock:
                            self.cancelled.add(frame['target'])
                elif kind == 'shutdown':
                    log('shutdown requested')
                    break
                elif kind == 'video.lipsync':
                    self.requests.put(frame)
        except (ValueError, OSError):
            pass
        self.shutdown.set()
        self.requests.put(None)

    def is_cancelled(self, req_id):
        with self.lock:
            return self.shutdown.is_set() or req_id in self.cancelled


def main():
    send({'type': 'hello', 'protocol': PROTOCOL_VERSION, 'addon': ADDON_ID, 'version': ADDON_VERSION,
          'capabilities': [{'task': 'video.lipsync'}]})
    inbox = _Inbox()
    threading.Thread(target=inbox.read, daemon=True).start()
    while True:
        frame = inbox.requests.get()
        if frame is None:
            break
        req_id = frame.get('id')
        handle(req_id, frame.get('params') or {}, lambda: inbox.is_cancelled(req_id))
        with inbox.lock:
            inbox.cancelled.discard(req_id)
    log('exiting')
    return 0


if __name__ == '__main__':
    sys.exit(main())
