"""Seeded straight-line stopping measurement for simulation adapters."""

import argparse
import copy
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot_core.config import Config
from robot_core.mission import GorevYoneticisi

FAULT_NAMES = ("actuator_delay", "speed_tracking", "braking_accel")


def combinations(base):
    for count in range(len(FAULT_NAMES) + 1):
        for selected in itertools.combinations(FAULT_NAMES, count):
            profile = copy.deepcopy(base)
            for name in FAULT_NAMES:
                profile[name]["enabled"] = name in selected
            yield ("temel" if not selected else "+".join(selected), profile)


def percentile(values, quantile):
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = math.ceil(quantile * len(ordered))
    return ordered[max(0, rank - 1)]


def distribution(values, percentile_p95, percentile_p99):
    return {"n": len(values), "mean": statistics.fmean(values) if values else math.nan,
            "p95": percentile(values, percentile_p95),
            "p99": percentile(values, percentile_p99),
            "worst": max(values) if values else math.nan}


def _case_record(adapter_name, seed, profile, scenario_path, initial_speed, obstacle,
                 start_x, front_offset):
    minimum_clearance = math.inf

    def after_headless(record):
        nonlocal minimum_clearance
        state = record["robot_state"]
        clearance = math.hypot(obstacle["x"] - state.x, obstacle["y"] - state.y)
        minimum_clearance = min(minimum_clearance,
                                clearance - obstacle["radius"] - front_offset)

    def after_mujoco(now, state, result):
        nonlocal minimum_clearance
        clearance = math.hypot(obstacle["x"] - state.x, obstacle["y"] - state.y)
        minimum_clearance = min(minimum_clearance,
                                clearance - obstacle["radius"] - front_offset)

    if adapter_name == "headless":
        from run_headless import run_scenario
        with open(scenario_path, "r", encoding="utf-8-sig") as handle:
            scenario = json.load(handle)
        scenario["robot_start"]["v"] = initial_speed
        temp_path = ROOT / "work" / "durma_olc_s1.json"
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_text(json.dumps(scenario), encoding="utf-8")
        result = run_scenario(str(temp_path), seed=seed, quiet=True,
                              motion_faults=profile, initial_speed=initial_speed,
                              on_step=after_headless, stop_on_brake_stop=True)
    else:
        from adapters.mujoco_runtime import run_mujoco_scenario
        result = run_mujoco_scenario("S1", seed=seed, quiet=True,
                                     motion_faults=profile, initial_speed=initial_speed,
                                     on_step=after_mujoco, stop_on_brake_stop=True)
    final_x = result["x"]
    final_y = result.get("y", 0.0)
    final_speed = result["speed"]
    final_clearance = (math.hypot(obstacle["x"] - final_x, obstacle["y"] - final_y)
                       - obstacle["radius"] - front_offset)
    if not math.isfinite(minimum_clearance):
        minimum_clearance = final_clearance
    return {"adapter": adapter_name, "seed": seed, "stopped": final_speed == 0.0,
            "stop_distance": final_x - start_x,
            "minimum_clearance": minimum_clearance,
            "final_clearance": final_clearance,
            "contact": minimum_clearance <= 0.0,
            "final_x": final_x, "final_y": final_y, "final_speed": final_speed}


def measure_all():
    config = Config(str(ROOT / "configs" / "default.json"))
    measurement = config.get("motion_measurement")
    start_seed = int(measurement["seed_start"])
    seeds = range(start_seed, start_seed + int(measurement["seed_count"]))
    scenario_path = ROOT / "configs" / "scenario_s1.json"
    with scenario_path.open("r", encoding="utf-8-sig") as handle:
        scenario = json.load(handle)
    obstacle = next(item for item in scenario["world"]
                    if item["class"].lower() in ("engel", "obstacle"))
    start_x = float(scenario["robot_start"].get("x", 0.0))
    base = copy.deepcopy(config.get("motion_faults"))
    initial_speed = float(measurement["initial_speed"])
    front_offset = float(config.get("safety.robot_on_ucu"))
    minimum_clearance = float(measurement["minimum_clearance"])
    percentile_p95 = float(measurement["percentile_p95"])
    percentile_p99 = float(measurement["percentile_p99"])
    original_update = GorevYoneticisi.guncelle
    GorevYoneticisi.guncelle = lambda self, v, battery, now, robot_state=None: (initial_speed, 0.0)
    rows = []
    try:
        for adapter_name in ("headless", "mujoco"):
            for profile_name, profile in combinations(base):
                cases = [_case_record(
                    adapter_name, seed, profile, scenario_path, initial_speed,
                    obstacle, start_x, front_offset) for seed in seeds]
                clearances = [case["minimum_clearance"] for case in cases]
                distances = [case["stop_distance"] for case in cases]
                row = {"adapter": adapter_name, "combination": profile_name,
                       "seed_count": len(cases), "stopped_count": sum(c["stopped"] for c in cases),
                       "contact_count": sum(c["contact"] for c in cases),
                       "min_clearance": min(clearances),
                       "distance": distribution(distances, percentile_p95, percentile_p99),
                       "clearance": distribution(clearances, percentile_p95, percentile_p99),
                       "failures": [c for c in cases if (not c["stopped"] or c["contact"] or
                                    c["minimum_clearance"] < minimum_clearance)]}
                rows.append(row)
                print(f"{adapter_name} {profile_name}: {row['stopped_count']}/{len(cases)} stopped; "
                      f"min gap={row['min_clearance']:.4f} m; contacts={row['contact_count']}",
                      flush=True)
    finally:
        GorevYoneticisi.guncelle = original_update
    return rows, minimum_clearance, measurement, float(config.get("safety.pay_obstacle"))


def _fmt(value):
    return "—" if not math.isfinite(value) else f"{value:.4f}"


def write_report(rows, minimum_clearance, measurement, obstacle_pay):
    lines = ["# Durma ölçümü — FAZ D", "",
             f"Tohumlar: {int(measurement['seed_start'])}–{int(measurement['seed_start']) + int(measurement['seed_count']) - 1}; "
             f"her adaptör/kombinasyonda {int(measurement['seed_count'])} koşu.",
             f"Başlangıç hızı: {measurement['initial_speed']:.2f} m/s; sabit S1 engeli; düz ve kaymasız kayan taban.",
             f"Kıyas metriği: engel yüzeyi ile robot burnu arası fiziksel boşluk; S1/S5 alt sınırı {minimum_clearance:.2f} m, temas yok ve duruş hızı 0.",
             f"TASARIM §8 engel payı: {obstacle_pay:.2f} m. Raporlanan mesafe, başlangıçtan son duruş konumuna katedilen x mesafesidir; P95/P99 fiziksel açıklık ayrıca gösterilir.", "",
             "| Adaptör | Kusur birleşimi | Seed | Durdu | Temas | Katedilen mesafe ort/P95/P99/en kötü (m) | Fiziksel açıklık ort/P95/P99/en kötü (m) | En küçük açıklık | Durum |",
             "|---|---|---:|---:|---:|---|---|---:|---|"]
    for row in rows:
        d, c = row["distance"], row["clearance"]
        passed = (row["stopped_count"] == row["seed_count"] and row["contact_count"] == 0 and
                  row["min_clearance"] >= minimum_clearance)
        distance_stats = "/".join(_fmt(d[key]) for key in ("mean", "p95", "p99", "worst"))
        clearance_stats = "/".join(_fmt(c[key]) for key in ("mean", "p95", "p99", "worst"))
        lines.append(f"| {row['adapter']} | {row['combination']} | {row['seed_count']} | "
                     f"{row['stopped_count']} | {row['contact_count']} | {distance_stats} | "
                     f"{clearance_stats} | {row['min_clearance']:.4f} m | {'GEÇTİ' if passed else 'KALDI'} |")
    lines += ["", "## Başarısız koşular", ""]
    failed_rows = [row for row in rows if row["failures"]]
    if failed_rows:
        lines.append("Ölçütü sağlayamayan kombinasyonlar; seed ayrıntıları KARARLAR.md'ye aktarılmalıdır.")
        for row, case in ((row, case) for row in failed_rows for case in row["failures"]):
            lines.append(f"- {row['adapter']} / {row['combination']} / seed {case['seed']}: "
                         f"minimum fiziksel açıklık {case['minimum_clearance']:.4f} m, "
                         f"durdu={case['stopped']}, temas={case['contact']}, "
                         f"son hız={case['final_speed']:.4f} m/s.")
    else:
        lines.append("Bütün kombinasyonlar 200 seed boyunca en az 0,15 m fiziksel açıklık, temas yok ve 0 son hız koşullarını sağladı.")
    (ROOT / "docs" / "DURMA_OLCUM.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    rows, minimum_clearance, measurement, obstacle_pay = measure_all()
    write_report(rows, minimum_clearance, measurement, obstacle_pay)
    failed = [row for row in rows if row["failures"]]
    total_runs = sum(row["seed_count"] for row in rows)
    print(f"Rapor yazıldı: docs/DURMA_OLCUM.md; {len(rows)} satır, "
          f"{total_runs} koşu, {len(failed)} kalan kombinasyon.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
