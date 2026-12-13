"""Measure first geometric S4 contact details for the FAZ B-2 failed groups."""

import contextlib
import io
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot_core.config import Config
from tools.durma_olc import combinations
from run_headless import run_scenario


SCENARIO_PATH = ROOT / "configs" / "scenario_s4_yuruyen_insan.json"
RESULTS_PATH = ROOT / "work" / "fazb2_s2_s4.json"
OUTPUT_PATH = ROOT / "work" / "fazb3_s4_teshis.json"
REPORT_PATH = ROOT / "docs" / "DURMA_OLCUM.md"
HUMAN_CLASSES = ("insan", "human", "person", "hayvan", "animal")


def percentile(values, quantile):
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def robot_motion_state(speed, previous_speed):
    if speed == 0.0:
        return "durmuş"
    if previous_speed == 0.0:
        return "yeniden kalkıyor"
    if previous_speed is not None and speed < previous_speed:
        return "frenliyor"
    return "hareket ediyor"


def new_case(adapter_name, seed, fault_name, profile, front_offset, dt,
             human_spec):
    first_contact = None
    previous_speed = None
    minimum_center_distance = math.inf
    minimum_human_surface_distance = math.inf
    minimum_front_clearance = math.inf

    def observe(state, risk, human_x, human_y, human_vx, human_vy):
        nonlocal first_contact
        nonlocal minimum_center_distance
        nonlocal minimum_human_surface_distance
        nonlocal minimum_front_clearance
        nonlocal previous_speed

        human_radius = float(human_spec.get("radius", 0.30))
        distance = math.hypot(human_x - state.x, human_y - state.y)
        human_surface_distance = distance - human_radius
        front_clearance = human_surface_distance - front_offset
        minimum_center_distance = min(minimum_center_distance, distance)
        minimum_human_surface_distance = min(
            minimum_human_surface_distance, human_surface_distance)
        minimum_front_clearance = min(minimum_front_clearance, front_clearance)

        contact_radius = 0.30 if adapter_name == "headless" else human_radius
        contact_threshold = front_offset + contact_radius
        if first_contact is None and distance <= contact_threshold:
            first_contact = {
                "seed": seed,
                "adapter": adapter_name,
                "faults": fault_name,
                "robot_speed_mps": state.v,
                "robot_x_m": state.x,
                "robot_y_m": state.y,
                "human_x_m": human_x,
                "human_y_m": human_y,
                "human_vx_mps": human_vx,
                "human_vy_mps": human_vy,
                "human_speed_mps": math.hypot(human_vx, human_vy),
                "human_radius_m": human_radius,
                "center_distance_m": distance,
                "human_surface_distance_m": human_surface_distance,
                "robot_front_clearance_m": front_clearance,
                "contact_threshold_m": contact_threshold,
                "risk_tier": risk.seviye if risk is not None else None,
                "robot_motion_state": robot_motion_state(state.v, previous_speed),
            }
        previous_speed = state.v

    if adapter_name == "headless":
        def on_step(frame):
            human = next((obj for obj in frame["world"].objects
                          if obj.class_name in HUMAN_CLASSES), None)
            if human is None:
                return
            human_x = human.x - human.vx * dt
            human_y = human.y - human.vy * dt
            observe(frame["robot_state"], frame["risk"], human_x, human_y,
                    human.vx, human.vy)

        with contextlib.redirect_stdout(io.StringIO()):
            result = run_scenario(
                str(SCENARIO_PATH), seed=seed, quiet=True, motion_faults=profile,
                on_step=on_step, camera_enabled=True)
    else:
        from adapters.mujoco_runtime import run_mujoco_scenario

        def on_step(now, state, result):
            human_x = (float(human_spec["x"])
                       + float(human_spec.get("vx", 0.0)) * (now - dt))
            human_y = (float(human_spec["y"])
                       + float(human_spec.get("vy", 0.0)) * (now - dt))
            observe(state, result.risk, human_x, human_y,
                    float(human_spec.get("vx", 0.0)),
                    float(human_spec.get("vy", 0.0)))

        result = run_mujoco_scenario(
            "S4", seed=seed, quiet=True, motion_faults=profile,
            on_step=on_step)

    runtime_contact_speed = result["person_contact_speed"]
    if (runtime_contact_speed is None) != (first_contact is None):
        raise RuntimeError(
            f"{adapter_name}/{fault_name}/{seed}: callback teması ile "
            "çalıştırma metriği uyuşmuyor")
    if first_contact is not None and not math.isclose(
            runtime_contact_speed, first_contact["robot_speed_mps"],
            rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(
            f"{adapter_name}/{fault_name}/{seed}: ilk temas hızı "
            "çalıştırma metriğiyle uyuşmuyor")

    return {
        "contact": first_contact,
        "minimum_center_distance_m": minimum_center_distance,
        "minimum_human_surface_distance_m": minimum_human_surface_distance,
        "minimum_robot_front_clearance_m": minimum_front_clearance,
    }


def summarize_contacts(records):
    contacts = [record["contact"] for record in records if record["contact"]]
    speeds = [contact["robot_speed_mps"] for contact in contacts]
    statuses = {}
    for contact in contacts:
        status = contact["robot_motion_state"]
        statuses[status] = statuses.get(status, 0) + 1
    return {
        "contact_seed_count": len(contacts),
        "contact_speed_mps": {
            "min": min(speeds) if speeds else None,
            "p50": percentile(speeds, 0.50),
            "max": max(speeds) if speeds else None,
        },
        "zero_speed_contacts": sum(speed == 0.0 for speed in speeds),
        "moving_contacts": sum(speed > 0.0 for speed in speeds),
        "robot_motion_states": statuses,
    }


def summarize_minima(records):
    center = [record["minimum_center_distance_m"] for record in records]
    surface = [record["minimum_human_surface_distance_m"] for record in records]
    return {
        "seed_count": len(records),
        "center_distance_m": {
            "min": min(center),
            "p1": percentile(center, 0.01),
            "p50": percentile(center, 0.50),
        },
        "human_surface_distance_m": {
            "min": min(surface),
            "p1": percentile(surface, 0.01),
            "p50": percentile(surface, 0.50),
        },
    }


def write_report(diagnostics, perfect_s4, source_rows):
    lines = [
        "",
        "## FAZ B-3 — S4 teşhisi",
        "",
        "İlk temas, simülasyon kayıtlarındaki geometrik proxy'dir: merkez uzaklığı "
        "`d = hypot(human.x - robot.x, human.y - robot.y)` için "
        "`d <= safety.robot_on_ucu + human.radius`. `safety.robot_on_ucu` "
        "0,35 m, S4 insan yarıçapı 0,30 m olduğundan eşik 0,65 m'dir. "
        "`run_headless.py:112–114` aynı metriği insan yarıçapını 0,30 m sabit "
        "kabul ederek kullanır; `adapters/mujoco_runtime.py:151–155` nesnenin "
        "yarıçapını kullanır. Bu bir çarpışma kuvveti/temas sensörü olayı değildir.",
        "İnsan yüzey uzaklığı burada istenen şekilde `d - human.radius`; robot "
        "burnu boşluğu ayrıca `d - human.radius - safety.robot_on_ucu` olarak "
        "ham JSON'da tutulur. Her seed'de yalnız ilk temas anı kaydedildi. "
        "Tam kayıt: `work/fazb3_s4_teshis.json`.",
        "",
        "### Kusursuz S4 — seed bazında minimum ayrılma dağılımı",
        "",
        "| Adaptör | Seed | Merkez uzaklığı min/P1/P50 (m) | İnsan yüzey uzaklığı min/P1/P50 (m) |",
        "|---|---:|---|---|",
    ]
    for adapter_name, summary in perfect_s4.items():
        center = summary["center_distance_m"]
        surface = summary["human_surface_distance_m"]
        lines.append(
            f"| {adapter_name} | {summary['seed_count']} | "
            f"{center['min']:.4f}/{center['p1']:.4f}/{center['p50']:.4f} | "
            f"{surface['min']:.4f}/{surface['p1']:.4f}/{surface['p50']:.4f} |")

    lines += [
        "",
        "Geçen üç grup: `headless/temel`, `headless/actuator_delay`, "
        "`mujoco/actuator_delay` (0 temas).",
        "",
        "Tek kusurlu S4 grupları:",
        "",
    ]
    for fault_name in ("actuator_delay", "speed_tracking", "braking_accel"):
        outcomes = [
            row for row in source_rows
            if row["scenario"] == "S4" and row["faults"] == fault_name
        ]
        result_text = ", ".join(
            f"{row['adapter']} {row['contacts']}/{row['n']} temas "
            f"({'GEÇTİ' if not row['failed_seeds'] else 'KALDI'})"
            for row in outcomes)
        lines.append(f"- `{fault_name}`: {result_text}.")

    lines += [
        "",
        "### Önceki 13 başarısız adaptör/kusur grubunda ilk temas",
        "",
        "| Adaptör | Kusur altkümesi | Temas seed | Hız min/P50/max (m/s) | Hız 0 | Hareketli | Frenliyor | Durmuş | Yeniden kalkıyor |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in diagnostics:
        summary = row["summary"]
        speeds = summary["contact_speed_mps"]
        statuses = summary["robot_motion_states"]
        lines.append(
            f"| {row['adapter']} | {row['faults']} | "
            f"{summary['contact_seed_count']} | "
            f"{speeds['min']:.4f}/{speeds['p50']:.4f}/{speeds['max']:.4f} | "
            f"{summary['zero_speed_contacts']} | {summary['moving_contacts']} | "
            f"{statuses.get('frenliyor', 0)} | {statuses.get('durmuş', 0)} | "
            f"{statuses.get('yeniden kalkıyor', 0)} |")

    text = REPORT_PATH.read_text(encoding="utf-8")
    marker = "\n## FAZ B-3 — S4 teşhisi"
    if marker in text:
        text = text.split(marker, 1)[0].rstrip()
    REPORT_PATH.write_text(text + "\n" + "\n".join(lines).lstrip("\n") + "\n",
                           encoding="utf-8")


def main():
    config = Config(str(ROOT / "configs" / "default.json"))
    measurement = config.get("motion_measurement")
    seed_start = int(measurement["seed_start"])
    seed_count = int(measurement["seed_count"])
    front_offset = float(config.get("safety.robot_on_ucu"))
    dt = float(config.get("mujoco.control_timestep"))
    scenario = json.loads(SCENARIO_PATH.read_text(encoding="utf-8"))
    human_spec = next(obj for obj in scenario["world"]
                      if obj["class"].lower() in HUMAN_CLASSES)
    baseline, *all_profiles = list(combinations(config.get("motion_faults")))
    profiles = {name: profile for name, profile in [baseline, *all_profiles]}

    source_rows = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    failed_groups = [
        row for row in source_rows
        if row["scenario"] == "S4" and row["failed_seeds"]
    ]
    if len(failed_groups) != 13:
        raise RuntimeError(
            f"FAZ B-2 ham verisinde 13 başarısız grup bekleniyordu; "
            f"{len(failed_groups)} bulundu")

    diagnostics = []
    for group in failed_groups:
        profile = profiles[group["faults"]]
        records = [
            new_case(group["adapter"], seed, group["faults"], profile,
                     front_offset, dt, human_spec)
            for seed in group["failed_seeds"]
        ]
        if any(record["contact"] is None for record in records):
            raise RuntimeError(
                f"{group['adapter']}/{group['faults']}: beklenen temas seed'i "
                "tekrar üretilemedi")
        row = {
            "adapter": group["adapter"],
            "faults": group["faults"],
            "seed_count": group["n"],
            "records": records,
            "summary": summarize_contacts(records),
        }
        diagnostics.append(row)
        summary = row["summary"]
        speeds = summary["contact_speed_mps"]
        print(
            f"{row['adapter']} {row['faults']}: "
            f"temas={summary['contact_seed_count']}; "
            f"hız={speeds['min']:.3f}/{speeds['p50']:.3f}/{speeds['max']:.3f}; "
            f"0 hız={summary['zero_speed_contacts']}, "
            f"hareketli={summary['moving_contacts']}",
            flush=True)

    perfect_s4 = {}
    for adapter_name, count in (("headless", seed_count), ("mujoco", 20)):
        records = [
            new_case(adapter_name, seed, "temel", profiles["temel"],
                     front_offset, dt, human_spec)
            for seed in range(seed_start, seed_start + count)
        ]
        perfect_s4[adapter_name] = summarize_minima(records)

    result = {
        "contact_definition": {
            "distance": "hypot(human.x - robot.x, human.y - robot.y)",
            "headless_threshold_m": front_offset + 0.30,
            "mujoco_threshold_m": front_offset + float(human_spec.get("radius", 0.30)),
            "human_surface_distance": "center_distance - human_radius",
            "robot_front_clearance": "center_distance - human_radius - robot_front_offset",
        },
        "perfect_s4": perfect_s4,
        "failed_groups": diagnostics,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(diagnostics, perfect_s4, source_rows)
    print(f"JSON: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
