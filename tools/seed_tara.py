"""Repeat the FAZ B-2 seeded acceptance sweep without adding it to kontrol.py."""
import argparse
import contextlib
import io
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot_core.config import Config
from robot_core.planner import Planner
from run_headless import run_scenario

def scenario_rows(start, count):
    config = Config(str(ROOT / "configs/default.json"))
    planner = Planner(config)
    failures = {}
    totals = {}
    for seed in range(start, start + count):
        for name, path, check in (
            ("S1", "configs/scenario_s1.json", lambda r: r["clearance"] >= .15 and r["speed"] == 0),
            ("S2", "configs/scenario_s2.json", lambda r: r["person_contact_speed"] is None or r["person_contact_speed"] == 0),
            ("S5", "configs/scenario_s5_kayip_kare.json", lambda r: r["clearance"] >= .15 and r["speed"] == 0),
            ("S6", "configs/scenario_s6.json", lambda r: r["sensor_stop_time"] is not None and r["sensor_stop_time"] - 5 <= 1.5 and r["speed"] == 0),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                result = run_scenario(str(ROOT / path), seed=seed, quiet=True,
                                      camera_enabled=True)
            totals[name] = totals.get(name, 0) + 1
            if not check(result): failures.setdefault(name, []).append(seed)
        for name, path, x_min, v_max in (
            ("S3-1.0m", "configs/scenario_s3_1m.json", 2.5, .30),
            ("S3-1.5m", "configs/scenario_s3_1_5m.json", 5.9, .80),
            ("S3-2.0m", "configs/scenario_s3_2m.json", 5.9, .80),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                result = run_scenario(str(ROOT / path), seed=seed, quiet=True)
            totals[name] = totals.get(name, 0) + 1
            if result["x"] < x_min or result["max_speed_in_corridor"] > v_max:
                failures.setdefault(name, []).append(seed)
        clear_samples = []
        def after_clear(frame):
            person = next((o for o in frame["world"].objects if o.class_name in ("insan", "human", "hayvan", "animal")), None)
            if person is not None:
                state = frame["robot_state"]
                if math.hypot(person.x-state.x, person.y-state.y) > 1.0:
                    clear_samples.append((state.x, state.v))
        with contextlib.redirect_stdout(io.StringIO()):
            s4 = run_scenario(str(ROOT / "configs/scenario_s4_yuruyen_insan.json"), seed=seed, quiet=True, on_step=after_clear)
        totals["S4"] = totals.get("S4", 0) + 1
        if s4["min_person_distance"] < .65 or s4["person_contact_speed"] is not None or not any(v >= .3 for _,v in clear_samples) or max((x for x,_ in clear_samples), default=0) < 4.9:
            failures.setdefault("S4", []).append(seed)
        rng = random.Random(seed)
        obstacles = []
        for x in (2.0, 2.7, 3.4, 4.1):
            ys = [-.25, 0.0, .25]
            rng.shuffle(ys)
            for y in ys[:rng.randint(1,3)]: obstacles.append((x+rng.uniform(-.08,.08),y))
        path = planner.plan((0.0,0.0),(6.0,0.0),obstacles)
        totals["S10"] = totals.get("S10",0)+1
        if not path or math.dist(path[-1],(6.0,0.0)) > .1 or not any(abs(y)>=.5 for _,y in path):
            failures.setdefault("S10",[]).append(seed)
        elif min(math.hypot(o[0]-(a[0]+max(0,min(1,((o[0]-a[0])*(b[0]-a[0])+(o[1]-a[1])*(b[1]-a[1]))/max((b[0]-a[0])**2+(b[1]-a[1])**2,1e-12)))*(b[0]-a[0])), o[1]-(a[1]+max(0,min(1,((o[0]-a[0])*(b[0]-a[0])+(o[1]-a[1])*(b[1]-a[1]))/max((b[0]-a[0])**2+(b[1]-a[1])**2,1e-12)))*(b[1]-a[1]))) - .45 for o in obstacles for a,b in zip(path,path[1:])) < .15:
            failures.setdefault("S10",[]).append(seed)
    return totals, failures

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baslangic",type=int,required=True)
    p.add_argument("--adet",type=int,required=True)
    args=p.parse_args(argv)
    totals, failures=scenario_rows(args.baslangic,args.adet)
    report={"seed_start":args.baslangic,"seed_count":args.adet,"totals":totals,"passed":{k:totals[k]-len(failures.get(k,[])) for k in totals},"failures":failures}
    out=ROOT/"work"/f"seed_tara_{args.baslangic}_{args.adet}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    for name,n in totals.items(): print(f"{name}: {n-len(failures.get(name,[]))}/{n} geçti; kaldı={len(failures.get(name,[]))}; seed={failures.get(name,[])}")
    print(f"JSON: {out}")
    return 1 if failures else 0

if __name__ == "__main__": raise SystemExit(main())
