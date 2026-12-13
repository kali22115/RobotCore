"""Temporarily disable safety rules, requiring contract tests to catch each mutant."""
import argparse
import contextlib
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKUP_ROOT = ROOT / "work" / "mutasyon_yedek"
MANIFEST = BACKUP_ROOT / "manifest.json"
MUTATIONS = (
    {"name":"e-stop kilidi","path":"robot_core/safety.py","old":"if self._acil_durdur_kilit:","new":"if False:","tests":["tests/test_safety_formula.py::test_elle_acil_durdurma_kilitlidir_ve_operator_sifirlar"]},
    {"name":"bayat veya eksik kare","path":"robot_core/loop.py","old":"if yas is None or yas > self.max_veri_yasi + 1e-9:","new":"if False:","tests":["tests/test_missing_frame_tolerance.py::test_hic_kare_gelmediyse_durdurur","tests/test_missing_frame_tolerance.py::test_yarim_saniyeden_uzun_kayip_durdurur"]},
    {"name":"geçersiz değer","path":"robot_core/validation.py","old":"if not math.isfinite(deg):","new":"if False:","tests":["tests/test_sensor_fault_models.py::test_single_nonfinite_ray_scenario_is_invalid_and_fails_stopped"]},
    {"name":"pil yüzde 10","path":"robot_core/mission.py","old":"if batarya < 10.0:","new":"if False:","tests":["tests/test_stage1_safety_contract.py::test_smoke_within_four_meters_stops_and_low_battery_enters_emergency"]},
    {"name":"4 m duman DUR","path":"robot_core/safety.py","old":"if (item.sinif == 'duman' and item.ileri_mesafe is not None","new":"if (False and item.sinif == 'duman' and item.ileri_mesafe is not None","tests":["tests/test_stage1_safety_contract.py::test_smoke_within_four_meters_stops_and_low_battery_enters_emergency"]},
    {"name":"1 m canlı DUR","path":"robot_core/safety.py","old":"<= self.live_stop_distance","new":"< 0.0","tests":["tests/test_safety_formula.py::test_yakindaki_insan_durdurur_ama_kilitlemez"]},
    {"name":"yeniden kalkış koruması","path":"robot_core/safety.py","old":"if now - self._recovery_since < self.recovery_delay:","new":"if False:","tests":["tests/test_stage1_safety_contract.py::test_sensor_fail_stop_resets_restart_guard_without_latching_risk_tier"]},
    {"name":"seviye histerezisi","path":"robot_core/safety.py","old":"elif now - self._lower_level_since >= self.level_release_delay:","new":"elif False:","tests":["tests/test_safety_formula.py::test_risk_seviyesi_agirlasmasi_hizli_hafiflemesi_1_saniye"]},
)

def sha(data): return hashlib.sha256(data).hexdigest()

@contextlib.contextmanager
def mutated_file(path, replacement):
    path = Path(path)
    original = path.read_bytes()
    original_hash = sha(original)
    try:
        path.write_bytes(replacement(original))
        yield
    finally:
        path.write_bytes(original)
        if sha(path.read_bytes()) != original_hash:
            raise RuntimeError(f"DOSYA GERİ YÜKLENEMEDİ: {path}")

def backup_all():
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    entries = {}
    for rel in sorted({m["path"] for m in MUTATIONS}):
        data = (ROOT / rel).read_bytes()
        dest = BACKUP_ROOT / "files" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        if sha(dest.read_bytes()) != sha(data):
            raise RuntimeError(f"YEDEK DOĞRULANAMADI: {dest}")
        entries[rel] = {"sha256": sha(data), "backup": str(dest.relative_to(ROOT))}
    MANIFEST.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return entries

def restore_all(entries=None):
    if entries is None:
        try:
            entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"UYARI: GERİ YÜKLEME DOĞRULANAMADI\nYedek manifesti okunamadı: {error}",
                  file=sys.stderr)
            return False
    mismatches = []
    for rel, item in entries.items():
        source = ROOT / item["backup"]
        target = ROOT / rel
        try:
            if not source.is_file():
                mismatches.append(f"yedek eksik: {source}")
                continue
            shutil.copyfile(source, target)
            if sha(target.read_bytes()) != item["sha256"]:
                mismatches.append(f"SHA-256 uyuşmaz: {target}")
        except OSError as error:
            mismatches.append(f"dosya geri yüklenemedi: {target}: {error}")
    if mismatches:
        print("UYARI: GERİ YÜKLEME DOĞRULANAMADI\n" + "\n".join(mismatches), file=sys.stderr)
        return False
    return True

def test_one(mutation, entries):
    rel = mutation["path"]
    backup = ROOT / entries[rel]["backup"]
    original = backup.read_bytes()
    text = original.decode("utf-8")
    old = mutation["old"]
    if text.count(old) != 1:
        raise RuntimeError(f"{mutation['name']}: hedef eşleşme sayısı {text.count(old)}, beklenen 1")
    target = ROOT / rel
    temp = text.replace(old, mutation["new"], 1).encode("utf-8")
    work = ROOT / "work" / "mutasyon" / re.sub(r"[^a-z0-9]+", "_", mutation["name"].lower())
    work.mkdir(parents=True, exist_ok=True)
    try:
        target.write_bytes(temp)
        result = subprocess.run([sys.executable,"-m","pytest","-q","-p","no:cacheprovider","--basetemp",str(work),*mutation["tests"]],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
        if not re.search(r"\b[1-9]\d* failed\b", result.stdout):
            raise AssertionError(f"{mutation['name']}: mutant test kırmadı (exit={result.returncode})\n{result.stdout[-4000:]}")
        return next((line.strip() for line in reversed(result.stdout.splitlines()) if re.search(r"\d+ failed",line)),"pytest failed")
    finally:
        shutil.copyfile(backup, target)
        if sha(target.read_bytes()) != entries[rel]["sha256"]:
            raise RuntimeError(f"DOSYA GERİ YÜKLENEMEDİ: {target}")

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geri-yukle",action="store_true")
    args=parser.parse_args(argv)
    if args.geri_yukle:
        return 0 if restore_all() else 1
    entries=backup_all()
    restored = False
    try:
        for mutation in MUTATIONS:
            summary=test_one(mutation,entries)
            print(f"YAKALANDI | {mutation['name']} | {summary} | SHA-256 doğrulandı",flush=True)
    finally:
        restored = restore_all(entries)
    if not restored: return 1
    print(f"Toplam {len(MUTATIONS)} mutant yakalandı; yedek: {BACKUP_ROOT}")
    return 0

if __name__ == "__main__": raise SystemExit(main())
