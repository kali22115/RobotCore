"""Download the optional EfficientDet-Lite0 asset and verify its SHA-256."""

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ('https://storage.googleapis.com/mediapipe-models/object_detector/'
          'efficientdet_lite0/float32/1/efficientdet_lite0.tflite')
# Recorded from the locally supplied 13,836,895-byte model file.
EXPECTED_SHA256 = '40338edf5ec70d43e318b0a716a84d4564cd1802759a7a07170c7e43796dbf58'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hedef', type=Path, default=ROOT / 'efficientdet_lite0.tflite',
                        help='hedef dosya yolu (varsayılan: depo kökü)')
    parser.add_argument('--force', action='store_true',
                        help='hedef varsa SHA-256 doğrulaması sonrası üzerine yaz')
    args = parser.parse_args(argv)
    target = args.hedef if args.hedef.is_absolute() else ROOT / args.hedef
    if target.exists() and not args.force:
        print(f'Dosya zaten var; korunuyor: {target}\nÜzerine yazmak için --force kullanın.',
              file=sys.stderr)
        return 2

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.part')
    try:
        request = urllib.request.Request(SOURCE, headers={'User-Agent': 'robot_core-model-fetch/1'})
        with urllib.request.urlopen(request, timeout=60) as response, partial.open('wb') as output:
            shutil.copyfileobj(response, output)
        digest = sha256_file(partial)
        if digest != EXPECTED_SHA256:
            raise ValueError(f'SHA-256 eşleşmedi: beklenen {EXPECTED_SHA256}, gelen {digest}')
        partial.replace(target)
        print(f'İndirildi: {target}\nBoyut: {target.stat().st_size} bayt\nSHA-256: {digest}')
        print('Bu özet kaynak/lisans doğrulaması değildir; lisans durumu docs/THIRD_PARTY.md içinde DOĞRULANMADI.')
        return 0
    except Exception as error:
        partial.unlink(missing_ok=True)
        print(f'İndirme/doğrulama başarısız: {type(error).__name__}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
