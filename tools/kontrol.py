"""Run the complete pytest suite and report counts plus wall-clock time."""

import re
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_TOKEN = re.compile(r"(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed)\b")


def main() -> int:
    base_temp = ROOT / 'work' / 'pytest-kontrol'
    base_temp.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
               '--basetemp', str(base_temp), 'tests']
    started = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                            errors='replace')
    elapsed = time.perf_counter() - started
    output = result.stdout or ''
    if output:
        safe_output = output if output.endswith('\n') else output + '\n'
        encoding = getattr(sys.stdout, 'encoding', None) or 'utf-8'
        if hasattr(sys.stdout, 'buffer'):
            sys.stdout.buffer.write(safe_output.encode(encoding, errors='replace'))
            sys.stdout.flush()
        else:
            sys.stdout.write(safe_output.encode(encoding, errors='replace').decode(
                encoding, errors='replace'))

    summary_line = next((line for line in reversed(output.splitlines())
                         if ' in ' in line and SUMMARY_TOKEN.search(line)), '')
    counts = {name: 0 for name in
              ('passed', 'failed', 'error', 'errors', 'skipped', 'xfailed', 'xpassed')}
    for count, label in SUMMARY_TOKEN.findall(summary_line):
        counts[label] += int(count)

    failed = counts['failed'] + counts['error'] + counts['errors']
    skipped = counts['skipped'] + counts['xfailed']
    print('Test özeti: geçti={passed}, kaldı={failed}, atlandı={skipped}, '
          'xpassed={xpassed}, süre={seconds:.2f} sn, pytest çıkış kodu={code}'.format(
              passed=counts['passed'], failed=failed, skipped=skipped,
              xpassed=counts['xpassed'], seconds=elapsed, code=result.returncode))
    if not summary_line:
        print('Pytest özet satırı bulunamadı; yukarıdaki ham çıktı incelenmeli.')
    return 1 if result.returncode != 0 or failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
