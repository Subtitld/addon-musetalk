"""Build the Haiku release zip.

    python3.14 tools/build_haiku.py [--out DIR]

PyInstaller has no Haiku bootloader, so on Haiku the add-on is not frozen: it
runs on HaikuPorts' Python. The zip holds, under the folder the manifest's
`executable` names:

    musetalk-addon/musetalk-addon  shell launcher (the manifest's executable)
    musetalk-addon/boot.py         puts app/ and lib/ on sys.path, calls main()
    musetalk-addon/app/            musetalk_haiku (the engine: MuseTalk 1.5 on
                                   numpy, ONNX Runtime and OpenCV, no PyTorch)
                                   and musetalk_addon (its stdlib-only
                                   _common.py: protocol, params, ffmpeg)
    musetalk-addon/lib/            pure-Python wheels from haiku/requirements.txt (none)

plus manifest.json, LICENSE and README.md at the root, as on the other
platforms. Everything else the add-on imports comes from Haiku packages the
manifest lists in `haiku_packages`; Subtitld checks they are installed and
offers to install the missing ones with pkgman: numpy, ONNX Runtime and OpenCV
(opencv_python_headless_python3.14: OpenCV 4.13's cv2 for Python 3.14, with
core, imgproc, imgcodecs, videoio on FFmpeg and dnn), the last two from
hpkg.subtitld.org.

The add-on is pure Python, so the zip builds anywhere, which is how the
release workflow builds it. The models download on first use, as on the other
platforms.
"""

from __future__ import annotations

import argparse
import json
import shutil
import stat
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLATFORM_LABEL = 'haiku-x86_64'

LAUNCHER = '''#!/bin/sh
# Subtitld add-on launcher for Haiku: runs the add-on on HaikuPorts' Python.
# Shell builtins and the package's own path only: the add-on may be started
# with a PATH that has neither dirname nor Python on it.
case $0 in */*) here=${{0%/*}} ;; *) here=. ;; esac
here=$(cd "$here" && pwd -P)
exec /boot/system/bin/{python} -I "$here/boot.py" "$@"
'''

# Runtimes the frozen builds bundle; on Haiku they come from Haiku packages,
# with their own licences, so their notices stay out of this zip.
FROZEN_RUNTIME_NOTICES = {'gcc-runtime', 'libquadmath', 'llvm-runtime', 'msvc-runtime', 'python-runtime-libs'}

# -I: no PYTHONPATH, user site or script folder from whoever started us
# (Subtitld's own environment must not leak into the add-on).
BOOT = '''import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, 'app'), os.path.join(here, 'lib')]
sys.argv[0] = os.path.join(here, {exe_name!r})

from {module} import {function}

sys.exit({function}())
'''


HAIKU_ENTRY = ('musetalk_haiku.__main__', 'main')
HAIKU_PACKAGES = ['musetalk_haiku', 'musetalk_addon']
# musetalk_addon's PyTorch bootstrap and worker do not run on Haiku.
HAIKU_LEAVE_OUT = {'musetalk_addon': ('__main__.py', '_bootstrap.py', '_worker.py')}

# What differs in the Haiku zip's manifest.json: the CPU engine, its models
# and the settings it reads (MuseTalk 1.5 only; batch size fixed at 1 by the
# ONNX exports; float32 by default, which is as fast as float16 on the CPU).
HAIKU_OVERRIDES = {
    'display_name': 'MuseTalk (lip-sync)',
    'summary': ('High-quality lip-sync via MuseTalk 1.5, the Haiku build: on the CPU through ONNX Runtime, '
                'no GPU or PyTorch. Downloads 4 GB of models on first use and needs about 5.5 GB of memory; '
                'slow, at least 5 seconds per video frame. MIT (MuseTalk); its face detector, InsightFace '
                'SCRFD, is for non-commercial research use.'),
    'license': ('MIT (wrapper, MuseTalk 1.5, sd-vae-ft-mse, Whisper, BiSeNet face parsing; ONNX export by '
                'arghyasur1991) + non-commercial research (InsightFace SCRFD face detector) + BSD-3-Clause '
                '(2DFAN4 face points)'),
    'startup_timeout_sec': 60,
}
HAIKU_SETTINGS = ('extra_margin', 'fps', 'use_float16')


def haiku_manifest(manifest: dict) -> dict:
    out = dict(manifest)
    out.update(HAIKU_OVERRIDES)
    fields = []
    for field in manifest.get('config_schema', {}).get('fields', []):
        if field['key'] not in HAIKU_SETTINGS:
            continue
        field = dict(field)
        if field['key'] == 'use_float16':
            field['default'] = False
            field['help'] = ('Use the float16 models: half the download (2.2 GB), but no faster on the CPU '
                             'and a little more memory.')
        fields.append(field)
    out['config_schema'] = {'fields': fields}
    return out


def _entry_point(pyproject: dict, exe_name: str) -> tuple[str, str]:
    """`module`, `function` of the console script named like the executable."""
    scripts = pyproject.get('project', {}).get('scripts', {})
    target = scripts.get(exe_name)
    if not target:
        raise SystemExit(f'FATAL: pyproject.toml has no [project.scripts] entry {exe_name!r}')
    module, _, function = target.partition(':')
    return module, function or 'main'


def _python_for(manifest: dict) -> str:
    """The HaikuPorts Python the add-on runs on, from `haiku_packages`."""
    for name in manifest.get('haiku_packages') or []:
        if name.startswith('python3.') and '_' not in name:
            return name
    raise SystemExit('FATAL: manifest.json haiku_packages names no python3.x package')


def _write(path: Path, text: str, executable: bool = False) -> None:
    path.write_text(text, encoding='utf-8', newline='\n')
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _zip(folder: Path, archive: Path) -> None:
    """Zip `folder`'s contents, keeping Unix modes (the launcher must stay
    executable; Subtitld puts the bits back on extraction)."""
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                zf.write(path, path.relative_to(folder).as_posix())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', type=Path, default=ROOT, help='where the zip goes (default: repo root)')
    args = parser.parse_args(argv)

    manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
    pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    if 'haiku' not in (manifest.get('platforms') or []):
        raise SystemExit('FATAL: manifest.json platforms has no "haiku"')

    exe_rel = Path(manifest['executable'])
    exe_name = exe_rel.name
    # Not the console script (musetalk_addon, which installs PyTorch): the
    # Haiku engine, which needs musetalk_addon's _common.py beside it.
    module, function = HAIKU_ENTRY
    packages = HAIKU_PACKAGES

    staging = ROOT / 'release-staging-haiku'
    shutil.rmtree(staging, ignore_errors=True)
    bundle = staging / exe_rel.parent
    (bundle / 'app').mkdir(parents=True)
    for package in packages:
        shutil.copytree(ROOT / package, bundle / 'app' / package,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', *HAIKU_LEAVE_OUT.get(package, ())))

    requirements = ROOT / 'haiku' / 'requirements.txt'
    (bundle / 'lib').mkdir()
    if requirements.is_file():
        # Pure-Python wheels only: anything with native code must be a Haiku
        # package, built for Haiku, not a wheel built for another system.
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps',
                        '--only-binary', ':all:', '--platform', 'any', '--implementation', 'py',
                        '--target', str(bundle / 'lib'), '-r', str(requirements)], check=True)

    _write(bundle / exe_name, LAUNCHER.format(python=_python_for(manifest)), executable=True)
    _write(bundle / 'boot.py', BOOT.format(exe_name=exe_name, module=module, function=function))

    _write(staging / 'manifest.json', json.dumps(haiku_manifest(manifest), indent=2, ensure_ascii=False) + '\n')
    for name in ('LICENSE', 'README.md'):
        shutil.copy2(ROOT / name, staging / name)
    if (ROOT / 'THIRD_PARTY_LICENSES').is_dir():
        shutil.copytree(ROOT / 'THIRD_PARTY_LICENSES', staging / 'THIRD_PARTY_LICENSES',
                        ignore=lambda folder, names: FROZEN_RUNTIME_NOTICES & set(names))

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / f'{manifest["id"]}-{manifest["version"]}-{PLATFORM_LABEL}.zip'
    archive.unlink(missing_ok=True)
    _zip(staging, archive)
    print(archive)
    return 0


if __name__ == '__main__':
    sys.exit(main())
