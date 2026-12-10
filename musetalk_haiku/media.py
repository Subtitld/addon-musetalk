"""ffmpeg: the sound in, the frames in, the video out.

Everything goes through the ffmpeg Subtitld names (SUBTITLD_FFMPEG_EXECUTABLE),
as files in the job's temporary folder, never through pipes: on Haiku a child
process with redirected files cannot be started once the models have run (see
run_ffmpeg).
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')

# Haiku's fork() fails with "Out of memory" once the models have run (it
# reserves room to copy what they wrote), and its posix_spawn forks too as soon
# as it has file actions to carry out. So on Haiku a shell is spawned with
# none, sets up ffmpeg's files itself and becomes ffmpeg. (As in the Wav2Lip
# add-on.)
_HAIKU = sys.platform.startswith('haiku')
_HAIKU_SCRIPT = 'err=$1; shift; exec "$@" </dev/null >/dev/null 2>"$err"'


class FfmpegError(Exception):
    pass


def run_ffmpeg(cmd):
    """Run ffmpeg to the end: (exit code, what it wrote on stderr)."""
    if not _HAIKU:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return proc.returncode, proc.stderr
    with tempfile.TemporaryDirectory(prefix='musetalk_') as folder:
        err = os.path.join(folder, 'errors.txt')
        exe = shutil.which(cmd[0]) or cmd[0]
        pid = os.posix_spawn('/bin/sh', ['sh', '-c', _HAIKU_SCRIPT, 'sh', err, exe, *cmd[1:]], os.environ)
        _, status = os.waitpid(pid, 0)
        errors = b''
        if os.path.exists(err):
            with open(err, 'rb') as f:
                errors = f.read()
        return os.waitstatus_to_exitcode(status), errors


def _check(result, what):
    code, errors = result
    if code != 0:
        raise FfmpegError(f'ffmpeg could not {what}: ' + errors.decode('utf-8', 'replace')[-400:])
    return errors


def is_image(path):
    return os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS


def decode_audio(ffmpeg, src, wav_path, rate=16000):
    """The sound of `src` as 16-bit mono WAV at `rate`."""
    _check(run_ffmpeg([ffmpeg, '-nostdin', '-y', '-v', 'error', '-i', src, '-vn', '-ac', '1',
                       '-ar', str(rate), '-c:a', 'pcm_s16le', '-f', 'wav', wav_path]), 'decode the audio')


_FPS = re.compile(rb'Stream #[^\n]*Video:[^\n]*?([\d.]+) fps')


def probe_fps(ffmpeg, video):
    """The video's frame rate as ffmpeg reports it, or None."""
    _, errors = run_ffmpeg([ffmpeg, '-nostdin', '-hide_banner', '-i', video])
    m = _FPS.search(errors)
    try:
        return float(m.group(1)) if m else None
    except ValueError:
        return None


def extract_frames(ffmpeg, video, folder, fps, max_frames):
    """At most `max_frames` frames of `video`, resampled to `fps`, as
    folder/00000000.png ... Returns their paths in order."""
    os.makedirs(folder, exist_ok=True)
    _check(run_ffmpeg([ffmpeg, '-nostdin', '-y', '-v', 'error', '-i', video, '-an', '-sn',
                       '-vf', f'fps={fps}', '-frames:v', str(max(1, int(max_frames))),
                       '-start_number', '0', os.path.join(folder, '%08d.png')]), 'read the video')
    return sorted(os.path.join(folder, n) for n in os.listdir(folder) if n.endswith('.png'))


def encode(ffmpeg, frames_pattern, fps, audio, output):
    """The frames (an image2 pattern) at `fps` with the sound of `audio`, as
    H.264 (CRF 18, as upstream) and AAC; MPEG-4 part 2 at its best quality
    when the ffmpeg has no x264 (Haiku's has none)."""
    def cmd(codec):
        return [ffmpeg, '-nostdin', '-y', '-v', 'error', '-framerate', str(fps), '-i', frames_pattern,
                '-i', audio, '-map', '0:v:0', '-map', '1:a:0',
                '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', *codec, '-pix_fmt', 'yuv420p',
                '-c:a', 'aac', '-b:a', '192k', '-shortest', output]

    code, errors = run_ffmpeg(cmd(['-c:v', 'libx264', '-crf', '18']))
    if code != 0 and b"Unknown encoder 'libx264'" in errors:
        code, errors = run_ffmpeg(cmd(['-c:v', 'mpeg4', '-q:v', '2']))
    _check((code, errors), 'write the video')
