"""Measure S2/S4 across the approved motion fault subsets and seeds."""
import contextlib, copy, io, json, math, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from robot_core.config import Config
from tools.durma_olc import combinations
from run_headless import run_scenario

def pct(values,q):
    values=sorted(values)
    return values[max(0,math.ceil(q*len(values))-1)] if values else None

def measure(adapter, scenario, seed, profile):
    config=Config(str(ROOT/'configs/default.json'))
    radius=config.get('safety.robot_on_ucu')
    human_radius=.30
    center_min=math.inf
    surface_min=math.inf
    def headless(frame):
        nonlocal center_min,surface_min
        robot=frame['robot_state']
        for obj in frame['world'].objects:
            if obj.class_name in ('insan','human','person','hayvan','animal'):
                d=math.hypot(obj.x-robot.x,obj.y-robot.y)
                center_min=min(center_min,d)
                surface_min=min(surface_min,d-radius-obj.radius)
    def mujoco(now,state,result):
        nonlocal center_min,surface_min
        # S4's human path is fixed in the scenario and advances linearly.
        spec=json.loads((ROOT/'configs/scenario_s4_yuruyen_insan.json' if scenario=='S4' else ROOT/'configs/scenario_s2.json').read_text(encoding='utf-8'))
        person=next(o for o in spec['world'] if o['class']=='insan')
        d=math.hypot(person['x']+person.get('vx',0)*now-state.x,person['y']+person.get('vy',0)*now-state.y)
        center_min=min(center_min,d); surface_min=min(surface_min,d-radius-person.get('radius',human_radius))
    if adapter=='headless':
        path=ROOT/('configs/scenario_s2.json' if scenario=='S2' else 'configs/scenario_s4_yuruyen_insan.json')
        with contextlib.redirect_stdout(io.StringIO()): result=run_scenario(str(path),seed=seed,quiet=True,motion_faults=profile,on_step=headless)
        return {'seed':seed,'contact_speed':result['person_contact_speed'],'center_min':center_min,'surface_min':surface_min}
    from adapters.mujoco_runtime import run_mujoco_scenario
    result=run_mujoco_scenario(scenario,seed=seed,quiet=True,motion_faults=profile,on_control=mujoco)
    return {'seed':seed,'contact_speed':result['person_contact_speed'],'center_min':center_min,'surface_min':surface_min}

def main():
    config=Config(str(ROOT/'configs/default.json'))
    m=config.get('motion_measurement'); start=int(m['seed_start']); count=int(m['seed_count'])
    base=copy.deepcopy(config.get('motion_faults'))
    rows=[]
    for adapter,n in (('headless',count),('mujoco',20)):
      for name,profile in combinations(base):
       for scenario in ('S2','S4'):
        cases=[measure(adapter,scenario,seed,profile) for seed in range(start,start+n)]
        contacts=[r for r in cases if r['contact_speed'] is not None]
        fails=[r['seed'] for r in contacts if scenario=='S2' and r['contact_speed']!=0.0]
        fails += [r['seed'] for r in contacts if scenario=='S4']
        row={'adapter':adapter,'scenario':scenario,'faults':name,'n':n,'contacts':len(contacts),'contact_speed_failures':fails,'center_m':{k:pct([r['center_min'] for r in cases],q) for k,q in [('min',0.01),('p1',0.01),('p50',0.5)]},'surface_gap_m':{k:pct([r['surface_min'] for r in cases],q) for k,q in [('min',0.01),('p1',0.01),('p50',0.5)]},'failed_seeds':fails}
        row['center_m']['min']=min(r['center_min'] for r in cases)
        row['surface_gap_m']['min']=min(r['surface_min'] for r in cases)
        rows.append(row)
        print(f"{adapter} {scenario} {name}: {n} koşu, temas={len(contacts)}, ihlal={len(fails)}",flush=True)
    out=ROOT/'work/fazb2_s2_s4.json'; out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    report=ROOT/'docs/DURMA_OLCUM.md'
    text=report.read_text(encoding='utf-8')
    lines=['','## FAZ B-2 — S2/S4 hareket kusurları','',f"Headless: seed {start}–{start+count-1}; MuJoCo: {start}–{start+19}. Kusur kombinasyonları, kusursuz temel dahil, üç hareket kusurunun tüm 8 altkümesidir. S2 ölçütü temas anı hızı 0; S4 ölçütü temas yok. S4'te 0,65 m bir kabul eşiği olarak kullanılmadı. İnsan yarıçapı ölçümde çıkarıldı. Tam veriler `work/fazb2_s2_s4.json` dosyasındadır.",'','| Adaptör | Senaryo | Kusur | Seed | Temas | Merkez min/P1/P50 (m) | Yüzey boşluğu min/P1/P50 (m) | Sonuç |','|---|---|---|---:|---:|---|---|---|']
    for r in rows:
      c=r['center_m']; g=r['surface_gap_m']; passed=not r['contact_speed_failures']
      lines.append(f"| {r['adapter']} | {r['scenario']} | {r['faults']} | {r['n']} | {r['contacts']} | {c['min']:.4f}/{c['p1']:.4f}/{c['p50']:.4f} | {g['min']:.4f}/{g['p1']:.4f}/{g['p50']:.4f} | {'GEÇTİ' if passed else 'KALDI'} |")
    report.write_text(text+'\n'.join(lines)+'\n',encoding='utf-8')
    return int(any(r['contact_speed_failures'] for r in rows))

if __name__=='__main__': raise SystemExit(main())
