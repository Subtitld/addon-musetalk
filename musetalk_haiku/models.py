"""The ONNX models, where they come from, and their download.

MuseTalk 1.5 as ONNX: arghyasur1991's export for LiveTalk-Unity (MIT; its
README sends people to a Google Drive zip), re-uploaded to Hugging Face by
DgDev91 with no licence of its own. The UNet's weights are MuseTalk 1.5's
(musetalkV15/unet.pth, checked byte for byte), the VAE is sd-vae-ft-mse, the
audio encoder Whisper-tiny's encoder giving all its hidden states, the face
parser BiSeNet (face-parsing.PyTorch): MuseTalk's own models, MIT.

The face is found by InsightFace's SCRFD-2.5G and its 68 points by 2DFAN4
(face_alignment), both from FaceFusion's model repository: InsightFace's
models are for non-commercial research use; face_alignment is BSD-3-Clause.

Every file is pinned to a revision and checked by sha256 as it downloads, into
<cache>/onnx/ (the add-on cache: SUBTITLD_ADDON_CACHE, else
~/.cache/subtitld/musetalk). A file already there with the right size is used
as is.
"""

import hashlib
import os
import urllib.error
import urllib.request

MUSETALK_REPO = 'DgDev91/MuseTalk-ONNX'
MUSETALK_REVISION = '79550fb510b18ea14e425a1ddf8d99693fb5cdc8'
FACE_REPO = 'facefusion/models-3.0.0'
FACE_REVISION = '728b9659bd9691bf32cbf7f61af478d94b7ba81e'

# name -> (repo, revision, bytes, sha256)
FILES = {
    'scrfd_2.5g.onnx': (FACE_REPO, FACE_REVISION, 3295067,
                        '2c07342347cef21a619c49dd5664fb8c09570ae9eda5bff3e385c11eafc45ada'),
    '2dfan4.onnx': (FACE_REPO, FACE_REVISION, 97904803,
                    '678c6fa539d52335a31c980feefdf4a6e02d781d83dce00af8a894f114557285'),
    'face_parsing.onnx': (MUSETALK_REPO, MUSETALK_REVISION, 52685389,
                          'df60cec8e8bcb925fd071ae58fc6f4c723100775a839d1f0294eeced195464f8'),
    'positional_encoding.onnx': (MUSETALK_REPO, MUSETALK_REVISION, 7681028,
                                 'a9c1c94086918297e98ab2bf9e32833a5c4a8b7b20664f9c0611196dc0ea6b25'),
    'whisper_encoder.onnx': (MUSETALK_REPO, MUSETALK_REVISION, 32891369,
                             '5e4a52e49f0e0806de1c3d40fa64972f38ad82941729450352d2567edf39717d'),
    'vae_encoder.onnx': (MUSETALK_REPO, MUSETALK_REVISION, 136729981,
                         '6e75640e0ea246d3be29c0a52751649afd3237b23a83fcbffb9db954a7d25c97'),
    'vae_decoder.onnx': (MUSETALK_REPO, MUSETALK_REVISION, 198059649,
                         '166808cfc8804996a539f9b191e705be4f2fa216cd3835a7d7a207bc30c99568'),
    'unet.onnx': (MUSETALK_REPO, MUSETALK_REVISION, 726876,
                  'dd38a9ce64e616fe69b52b3915ad5bfa95b809f3ad294a54dbd0cdc39f4ae7b5'),
    'unet.onnx.data': (MUSETALK_REPO, MUSETALK_REVISION, 3399791360,
                       '4a451fc7200bec7692d5d6eaf7b6cc7a24eb4d30c87734cd202fbb6581318c72'),
    'vae_encoder_fp16.onnx': (MUSETALK_REPO, MUSETALK_REVISION, 68404864,
                              'a0fb212df8a408e162a2c9be15fd653e4c3f707333718975919f443233908e36'),
    'vae_decoder_fp16.onnx': (MUSETALK_REPO, MUSETALK_REVISION, 99082054,
                              'cba213d86d4390ab167ee42940984b51a1591d343b52875ea795a932a4478b2b'),
    'unet_fp16.onnx': (MUSETALK_REPO, MUSETALK_REVISION, 1644748670,
                       '7651ff47ea3873967b5717843daa668172781d6c0922cce9f70a7deac3d7e36b'),
}

COMMON = ('scrfd_2.5g.onnx', '2dfan4.onnx', 'face_parsing.onnx', 'positional_encoding.onnx',
          'whisper_encoder.onnx')
FP32 = ('vae_encoder.onnx', 'vae_decoder.onnx', 'unet.onnx', 'unet.onnx.data')
FP16 = ('vae_encoder_fp16.onnx', 'vae_decoder_fp16.onnx', 'unet_fp16.onnx')

_USER_AGENT = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Subtitld-Addon'


class DownloadError(Exception):
    """A model could not be fetched; `network` tells a connection failure from a bad file."""

    def __init__(self, message, network=False):
        super().__init__(message)
        self.network = network


def needed(fp16):
    return COMMON + (FP16 if fp16 else FP32)


def url(name):
    repo, revision, _, _ = FILES[name]
    return f'https://huggingface.co/{repo}/resolve/{revision}/{name}'


def present(folder, name):
    path = os.path.join(folder, name)
    return os.path.isfile(path) and os.path.getsize(path) == FILES[name][2]


def _fetch(name, dest, on_bytes, is_cancelled):
    _, _, size, sha256 = FILES[name]
    tmp = dest + '.part'
    digest = hashlib.sha256()
    req = urllib.request.Request(url(name), headers={'User-Agent': _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, 'wb') as fh:
            while True:
                if is_cancelled():
                    raise KeyboardInterrupt
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                digest.update(chunk)
                on_bytes(len(chunk))
    except urllib.error.HTTPError as exc:
        _unlink(tmp)
        raise DownloadError(f'HTTP {exc.code} for {url(name)}') from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        _unlink(tmp)
        raise DownloadError(f'network error fetching {url(name)}: {exc}', network=True) from exc
    except BaseException:
        _unlink(tmp)
        raise
    if os.path.getsize(tmp) != size or digest.hexdigest() != sha256:
        _unlink(tmp)
        raise DownloadError(f'{name} did not match its checksum; download it again')
    os.replace(tmp, dest)


def _unlink(path):
    try:
        os.remove(path)
    except OSError:
        pass


def ensure(folder, fp16, progress=lambda fraction, message: None, is_cancelled=lambda: False):
    """Download what is missing of the models the run needs into `folder`.
    progress(fraction 0..1 of the bytes, message). Raises DownloadError, or
    KeyboardInterrupt when cancelled."""
    os.makedirs(folder, exist_ok=True)
    missing = [n for n in needed(fp16) if not present(folder, n)]
    total = sum(FILES[n][2] for n in missing) or 1
    done = [0]
    for name in missing:
        def on_bytes(n, _name=name):
            done[0] += n
            progress(done[0] / total, f'Downloading {_name}')
        progress(done[0] / total, f'Downloading {name}')
        _fetch(name, os.path.join(folder, name), on_bytes, is_cancelled)
    progress(1.0, 'Models ready')
    return {n: os.path.join(folder, n) for n in needed(fp16)}
