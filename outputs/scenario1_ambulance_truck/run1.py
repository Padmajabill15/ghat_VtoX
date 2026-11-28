import sys, json, math
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd
from pathlib import Path
from ghat.sim import Sim, SimParams, MODES
from ghat.sim_road import load_road
from ghat.alerts import stats, alerts, driver_warnings
R = Path(sys.argv[1]); d = R/"outputs/agumbe_v30"
road = load_road(d, verbose=False); po = pd.read_csv(d/"pullouts.csv"); hp = pd.read_csv(d/"hairpins.csv")
rsu = [round(float(v)) for v in (hp.s_start_m+hp.s_end_m)/2]
z = road.df.z_m.to_numpy(); ud = 1 if z[-1]>=z[0] else -1
sched = [(0.0, ud, "truck"), (60.0, -ud, "ambulance")]
out = {"rsu": rsu, "ud": ud}
def run(mode, mw, tag):
    p = SimParams(mode=mode, duration_s=3600.0, arrival_rate_vph=0.0, rsu_s=tuple(rsu), min_warn_m=float(mw), seed=1)
    s = Sim(road, po, p, schedule=sched); s.track_every_s = 1.0
    veh, meet, summ = s.run()
    tr = pd.DataFrame(s.track, columns=["t","vid","dir","pos"]); tr.to_csv(f"track_{tag}.csv", index=False)
    meet.to_csv(f"meet_{tag}.csv", index=False); veh.to_csv(f"veh_{tag}.csv", index=False)
    out[tag] = dict(mode=mode, min_warn=mw, summ={k:(None if isinstance(v,float) and math.isnan(v) else (v.item() if hasattr(v,'item') else v)) for k,v in summ.items()},
        stats={k:(None if isinstance(v,float) and math.isnan(v) else v) for k,v in stats(meet,veh).items()},
        alerts=alerts(meet,veh), warnings=driver_warnings(meet,veh))
for m in MODES: run(m, 200, m+"_200")
run("v2v_rsu", 0, "v2v_rsu_0"); run("v2v_no_rsu", 0, "v2v_no_rsu_0")
json.dump(out, open("res.json","w"), indent=1, default=str)
# road facts
df = road.df
out2 = dict(length_m=road.length, z0=float(z[0]), z1=float(z[-1]), zmin=float(z.min()), zmax=float(z.max()),
  rise_total=float(np.clip(np.diff(z),0,None).sum()), fall_total=float(np.clip(-np.diff(z),0,None).sum()),
  grad_mean=float(np.abs(df.gradient_pct).mean()), grad_max=float(np.abs(df.gradient_pct).max()),
  grad_p90=float(np.percentile(np.abs(df.gradient_pct),90)),
  blind_share=float(df.blind.mean()), n_hp=len(hp), hp_rmin=float(hp.min_radius_m.min()), hp_rmed=float(hp.min_radius_m.median()),
  n_po=len(po), required_mean=float(df.required_m.mean()), required_max=float(df.required_m.max()))
json.dump(out2, open("road.json","w"), indent=1)
print(json.dumps(out2, indent=1))
