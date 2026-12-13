"""One-at-a-time S1 sensitivity sweep for the three approved motion faults."""
import copy, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from robot_core.config import Config
from robot_core.mission import GorevYoneticisi
from tools.durma_olc import _case_record

def levels(start,step,end,direction=1):
    result=[]; i=0
    while True:
        value=round(start+direction*i*step,10)
        if (direction>0 and value>end+1e-9) or (direction<0 and value<end-1e-9): break
        result.append(value); i+=1
    return result

def main():
    config=Config(str(ROOT/'configs/default.json')); m=config.get('motion_measurement'); scan=config.get('motion_sensitivity_scan')
    start=int(m['seed_start']); count=int(m['seed_count']); threshold=float(m['minimum_clearance']); speed=float(m['initial_speed'])
    scenario=ROOT/'configs/scenario_s1.json'; spec=json.loads(scenario.read_text(encoding='utf-8-sig'))
    obstacle=next(o for o in spec['world'] if o['class'].lower() in ('engel','obstacle'))
    x0=float(spec['robot_start'].get('x',0)); front=float(config.get('safety.robot_on_ucu'))
    original=GorevYoneticisi.guncelle
    GorevYoneticisi.guncelle=lambda self,v,battery,now,robot_state=None:(speed,0.0)
    axes=(('actuator_delay',levels(scan['actuator_delay_start'],scan['actuator_delay_step'],scan['actuator_delay_max']), 'seconds'),
          ('speed_tracking',levels(scan['speed_tracking_start'],scan['speed_tracking_step'],scan['speed_tracking_max']), 'factor'),
          ('braking_accel',levels(scan['braking_accel_start'],scan['braking_accel_step'],scan['braking_accel_min'],-1), 'factor'))
    rows=[]
    try:
      for name,values,field in axes:
       breaking=None
       for value in values:
        profile=copy.deepcopy(config.get('motion_faults'))
        for fault in profile: profile[fault]['enabled']=fault==name
        profile[name][field]=value
        cases=[_case_record('headless',seed,profile,scenario,speed,obstacle,x0,front) for seed in range(start,start+count)]
        min_gap=min(c['minimum_clearance'] for c in cases)
        broken=min_gap<threshold
        row={'fault':name,'value':value,'n':count,'minimum_surface_gap_m':min_gap,'contacts':sum(c['contact'] for c in cases),'broken':broken,'failure_seeds':[c['seed'] for c in cases if c['minimum_clearance']<threshold]}
        if name == 'braking_accel':
         row['effective_braking_accel_mps2'] = float(config.get('robot.max_accel')) * value
        rows.append(row)
        effective = (f"; etkin fren ivmesi={row['effective_braking_accel_mps2']:.3f} m/s²"
                     if name == 'braking_accel' else '')
        print(f"{name}={value:g}: min boşluk={min_gap:.4f} m; ölçüt={'KIRILDI' if broken else 'sağlandı'}{effective}",flush=True)
        if broken:
          breaking=row; break
       if breaking is None:
        last_tested=next(r for r in reversed(rows) if r['fault']==name)
        terminal={'fault':name,'value':'>sınır','n':count,'minimum_surface_gap_m':last_tested['minimum_surface_gap_m'],'contacts':last_tested['contacts'],'broken':False,'failure_seeds':[]}
        if name == 'braking_accel':
         terminal['effective_braking_accel_mps2'] = float(config.get('robot.max_accel')) * values[-1]
        rows.append(terminal)
    finally: GorevYoneticisi.guncelle=original
    out=ROOT/'work/duyarlilik_tarama.json'; out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    report=ROOT/'docs/DURMA_OLCUM.md'; text=report.read_text(encoding='utf-8')
    lines=['','## FAZ B-3 — güvenlik payı (tekil kusur duyarlılık taraması)','',f"S1, headless, tohumlar {start}–{start+count-1}, başlangıç hızı {speed:.2f} m/s. Her turda yalnız bir kusur etkin; diğerleri nominal/kapalıdır. Gecikme 0,10 s'den 0,05 s adımla 1,00 s'ye; hız çarpanı 1,10'dan 0,10 adımla 2,00'ye; fren çarpanı 0,75'ten 0,05 adımla 0,20'ye tarandı. Kırılma, minimum fiziksel yüzey-burun boşluğunun {threshold:.2f} m altına inmesidir. Varsayılan config profili değiştirilmedi. Ham sonuç: `work/duyarlilik_tarama.json`.",'','| Kusur | İlk kırılma değeri | Kırılan seed sayısı | En kötü fiziksel boşluk (m) | Etkin fren ivmesi (m/s²) |','|---|---:|---:|---:|---:|']
    for name,_,_ in axes:
      row=next(r for r in rows if r['fault']==name and r['broken']) if any(r['fault']==name and r['broken'] for r in rows) else next(r for r in reversed(rows) if r['fault']==name)
      val=row['value']; valtxt=">sınır" if val=='>sınır' else f"{val:g}"
      gap=f"{row['minimum_surface_gap_m']:.4f}" if row['minimum_surface_gap_m'] is not None else '—'
      acceleration = (f"{row['effective_braking_accel_mps2']:.2f}"
                      if 'effective_braking_accel_mps2' in row else '—')
      lines.append(f"| {name} | {valtxt} | {len(row['failure_seeds'])} | {gap} | {acceleration} |")
    report.write_text(text+'\n'.join(lines)+'\n',encoding='utf-8')
    return 0
if __name__=='__main__': raise SystemExit(main())
