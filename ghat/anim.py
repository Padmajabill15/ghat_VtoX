"""Cartoon view: an animated side-view of the hill road for any simulator run (optional app feature).

Shows small cartoon vehicles climbing / descending a drawn hill, warnings as speech bubbles, pull-outs,
stand-offs, collisions, and vehicles turning off to the other route when the jam limit diverts them.

Self-contained and read-only: it never changes the simulation or its results.
  attach(sim)                 -> call before sim.run(); records every vehicle once a second
  payload(sim, veh, meet, ..) -> plain dict with the road, the recorded motion and the events
  html(payload)               -> one HTML page (canvas + JavaScript) for streamlit.components.v1.html
To remove the feature: delete this file and the block marked "cartoon view" in app.py.
"""
import json
import math

import numpy as np

STATE = {"queue": "q", "drive": "d", "to_pullout": "p", "in_pullout": "i", "diverted": "x"}


def attach(sim, every_s=1.0):
    """Wrap sim.step so that, every `every_s` seconds, each active vehicle's position and state are stored
    in sim.anim = {vid: {"t0", "p": [pos m], "s": "dqpix", "r": "01" reversing}}. Results are unchanged."""
    sim.anim, sim.anim_every = {}, float(every_s)
    k = max(1, round(every_s / sim.p.dt))
    orig = sim.step

    def step():
        orig()
        if round(sim.t / sim.p.dt) % k:
            return
        for v in sim.vehicles:
            st = STATE.get(v.state)
            rec = sim.anim.get(v.vid)
            if st is None or (rec is not None and rec["s"][-1:] == "x"):
                continue                                   # done, or already shown leaving
            if rec is None:
                rec = sim.anim[v.vid] = {"t0": round(sim.t, 1), "p": [], "s": "", "r": ""}
            rec["p"].append(round(float(v.pos), 1))
            rec["s"] += st
            rec["r"] += "1" if getattr(v, "reverse", False) else "0"
    sim.step = step
    return sim


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, 1)


def payload(sim, veh, meet, pullouts=None, hairpins=None, rsu=(), pois=None):
    road, L = sim.road, float(sim.L)
    s = np.asarray(road.s, float)
    z = road.df["z_m"].to_numpy(float) if "z_m" in road.df else np.zeros(len(s))
    w = max(1, int(400 / max(float(s[1] - s[0]) if len(s) > 1 else 5.0, 1e-6)))      # smooth ~400 m for drawing only
    if len(z) > w:
        z = np.convolve(np.pad(z, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
    n = min(400, len(s))
    idx = np.linspace(0, len(s) - 1, n).round().astype(int)
    blind, runs, start = np.asarray(road.blind, bool), [], None
    ds = float(s[1] - s[0]) if len(s) > 1 else 5.0
    for i, b in enumerate(np.append(blind, False)):
        if b and start is None:
            start = i
        elif not b and start is not None:
            runs.append([round(float(s[start]), 1), round(float(s[i - 1] + ds), 1)])
            start = None
    po = []
    for p in sim.po:
        if not p["end"]:
            po.append({"a": p["a"], "b": p["b"], "left_of": p.get("left_of", sim.up_dir)})
    hp = []
    if hairpins is not None and len(hairpins):
        hp = [round((float(a) + float(b)) / 2, 1) for a, b in zip(hairpins.s_start_m, hairpins.s_end_m)]
    vt = {int(r.vid): r.vtype for r in veh.itertuples()} if len(veh) else {}
    vehicles = []
    for vid, rec in getattr(sim, "anim", {}).items():
        v = next(w for w in sim.vehicles if w.vid == vid)
        vehicles.append({"id": vid, "type": vt.get(vid, v.vtype), "dir": v.dir, "t0": rec["t0"],
                         "p": rec["p"], "s": rec["s"], "r": rec["r"]})
    ev = []
    for m in (meet.itertuples() if len(meet) else []):
        e = {"a": int(m.a), "b": int(m.b), "t": _num(m.t), "s": _num(m.s_m), "gap": _num(getattr(m, "gap_m", None)),
             "warned": bool(getattr(m, "warned_before", False)), "near": bool(m.near_miss),
             "col": bool(m.collision), "tc": _num(getattr(m, "t_contact", None)),
             "y": _num(getattr(m, "yielder", None)), "td": _num(getattr(m, "t_decide", None)),
             "tw": _num(getattr(m, "t_deadlock_warn", None)), "tdl": _num(getattr(m, "t_deadlock", None)),
             "sq": bool(getattr(m, "squeeze", False))}
        ev.append(e)
    div = [{"t": d["t"], "id": d["vid"], "dir": d["dir"], "jam": d["jam_m"]} for d in getattr(sim, "diversions", [])]
    holds = [{"t": h["t"], "id": h["vid"]} for h in getattr(sim, "holds", [])]
    return {"L": L, "up": sim.up_dir, "dt": getattr(sim, "anim_every", 1.0), "tend": round(sim.t, 1),
            "v2v": bool(sim.v2v), "jam_km": getattr(sim.p, "jam_limit_m", 0) / 1000.0,
            "prof": [[round(float(s[i]), 1), round(float(z[i]), 1)] for i in idx], "blind": runs,
            "po": po, "hp": hp, "rsu": [float(x) for x in (rsu or [])] if sim.p.mode == "v2v_rsu" else [],
            "veh": vehicles, "ev": ev, "div": div, "holds": holds,
            "la": [dict(t=e["t"], id=e["vid"], k=e["kind"], po=e.get("po_id")) for e in getattr(sim, "lookahead_log", [])],
            "ab": [dict(t=e["t"], id=e["vid"], k=e["kind"], po=e.get("po_id"), d=round(e.get("dist_m", 0)))
                   for e in getattr(sim, "amb_log", [])],
            "rt": [dict(t=r["t"], id=r["vid"], m=round((r["ghat_s"] - r["other_s"]) / 60)) for r in getattr(sim, "route_log", [])],
            "notes": [dict(t=n["t"], id=n["vid"], kind=n["kind"], text=n["text"]) for n in getattr(sim, "fuel_notices", [])
                      if n["kind"] != "poi_start"],
            "pois": [] if pois is None or not len(pois) else
                    [dict(s=float(r.s_m), kind=str(r.kind), cat=str(r.category), name=str(r.name)) for r in pois.itertuples()]}


def html(data, height=520):
    return _PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":"))).replace("__H__", str(height - 70))


_PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{margin:0;font-family:Inter,system-ui,sans-serif;background:#fff;color:#222}
#bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:6px 4px;font-size:13px}
button,select{font:inherit;padding:3px 9px;border:1px solid #bbb;border-radius:6px;background:#f6f6f6;cursor:pointer}
button.on{background:#1b3d33;color:#fff;border-color:#1b3d33}
#t{flex:1;min-width:140px}#clock{min-width:70px;font-variant-numeric:tabular-nums;font-weight:600}
canvas{width:100%;display:block;border-radius:10px;cursor:grab}
#log{font-size:13px;color:#333;padding:4px 6px;height:20px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
</style></head><body>
<div id="bar"><button id="play">▶ Play</button>
<select id="spd"><option>1</option><option>5</option><option selected>10</option><option>30</option><option>60</option></select>×
<input id="t" type="range" min="0" step="0.5" value="0"><span id="clock">0:00</span>
<span>Zoom</span><button data-z="1" class="z on">Whole road</button><button data-z="2000" class="z">2 km</button><button data-z="600" class="z">600 m</button>
<label><input id="fol" type="checkbox" checked> follow the action</label>
<label title="Speak the warnings aloud (browser voice)"><input id="voi" type="checkbox"> 🔊 voice</label></div>
<canvas id="c"></canvas><div id="log"></div>
<script>
const D=__DATA__, H=__H__;
const cv=document.getElementById('c'), cx=cv.getContext('2d');
let W=0; function size(){W=cv.clientWidth; cv.width=W*devicePixelRatio; cv.height=H*devicePixelRatio; cv.style.height=H+'px'; cx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);} size(); addEventListener('resize',()=>{size();draw();});
const L=D.L, UP=D.up, O=s=>UP==1?s:L-s;            // metres from the BOTTOM entrance (left of screen)
const prof=D.prof.map(([s,z])=>[O(s),z]).sort((a,b)=>a[0]-b[0]);
const zs=prof.map(p=>p[1]); let zmin=Math.min(...zs), zmax=Math.max(...zs)+1e-6; const ZMIN=zmin, ZMAX=zmax;
function zrange(){ // height scale fitted to the visible stretch when zoomed (eased, so it does not jump)
  const a=ctr-span/2,b=ctr+span/2;let lo=1e9,hi=-1e9;for(const [x,z] of prof){if(x>=a-50&&x<=b+50){lo=Math.min(lo,z);hi=Math.max(hi,z);}}
  if(span>=L||lo>hi){lo=ZMIN;hi=ZMAX;} const need=Math.max(span*0.1,12); if(hi-lo<need){const m=(hi+lo)/2;lo=m-need/2;hi=m+need/2;}
  zmin+=(lo-zmin)*0.15; zmax+=(hi-zmax)*0.15;}
function zAt(x){let lo=0,hi=prof.length-1; if(x<=prof[0][0])return prof[0][1]; if(x>=prof[hi][0])return prof[hi][1];
  while(hi-lo>1){const m=(lo+hi)>>1; if(prof[m][0]<=x)lo=m; else hi=m;} const [x0,z0]=prof[lo],[x1,z1]=prof[hi]; return z0+(z1-z0)*(x-x0)/(x1-x0||1);}
let span=L, ctr=L/2; const PADX=110, TOP=70, BOT=95;
const X=x=>PADX+(x-(ctr-span/2))/span*(W-2*PADX), Y=x=>TOP+(zmax-zAt(x))/(zmax-zmin)*(H-TOP-BOT);
function ang(x){const d=Math.max(span/400,3); return Math.atan2(Y(x+d)-Y(x-d), X(x+d)-X(x-d));}
let T=0, playing=false, speed=10, follow=true, focus=null, last=performance.now();
const tr=document.getElementById('t'); tr.max=D.tend;
// ---------- events, as a time-ordered list ----------
const vt={}; D.veh.forEach(v=>vt[v.id]=v);
const nm=id=>{const v=vt[id]; if(!v)return '#'+id; return {car:'car',two_wheeler:'two-wheeler',truck:'truck',bus:'bus',ambulance:'ambulance'}[v.type]+' #'+id+(v.dir==UP?' (uphill)':' (downhill)');};
const EV=[];
D.ev.forEach(e=>{
  if(e.t!=null && !e.sq) EV.push({t:e.t,dur:6,ids:[e.a,e.b],kind:'warn',txt:(D.v2v&&e.warned?'⚠ warned: ':'👀 seen: ')+Math.round(e.gap)+' m apart',
     log:(D.v2v&&e.warned?'Warning sent to ':'Drivers see each other: ')+nm(e.a)+' and '+nm(e.b)+', '+Math.round(e.gap)+' m apart'});
  if(e.sq && e.t!=null) EV.push({t:e.t,dur:6,ids:[e.a,e.b],kind:'info',txt:'🏍 squeezing past',log:'Two-wheeler squeezes past: '+nm(e.a)+' / '+nm(e.b)});
  if(e.y!=null && e.td!=null) EV.push({t:e.td,dur:7,ids:[e.y],kind:'yield',txt:'↘ I will give way',log:nm(e.y)+' gives way and heads for a pull-out'});
  if(e.near && !e.col && e.t!=null) EV.push({t:e.t+0.5,dur:6,ids:[e.a,e.b],kind:'near',txt:'🟠 close call',log:'Close call between '+nm(e.a)+' and '+nm(e.b)});
  if(e.tw!=null) EV.push({t:e.tw,dur:10,ids:[e.a,e.b],kind:'stuck',txt:'⛔ stuck face to face',log:'Deadlock warning: '+nm(e.a)+' and '+nm(e.b)+' are stuck'});
  if(e.tdl!=null) EV.push({t:e.tdl,dur:10,ids:[e.a,e.b],kind:'stuck',txt:'⛔ deadlock: creeping past',log:'Deadlock: '+nm(e.a)+' and '+nm(e.b)+' creep past each other'});
  if(e.col) EV.push({t:(e.tc!=null?e.tc:e.t),dur:12,ids:[e.a,e.b],kind:'crash',txt:'💥 COLLISION',log:'COLLISION: '+nm(e.a)+' and '+nm(e.b)});
});
D.div.forEach(d=>EV.push({t:d.t,dur:20,ids:[d.id],kind:'div',txt:'↪ jam > '+D.jam_km+' km: other route',log:nm(d.id)+' is told the jam is '+(d.jam/1000).toFixed(1)+' km long and takes the other route'}));
(D.notes||[]).forEach(n=>{const fuel=n.kind.startsWith('fuel');const short=fuel?(n.kind==='fuel_entry'?'⛽ refuel before entering':n.kind==='fuel_empty'?'⛽ OUT OF FUEL':'⛽ '+(n.text.match(/about \d+ km left/)||['low fuel'])[0])
  :'📍 '+n.text.split(': ')[1].split(' (')[0]+' nearby';EV.push({t:n.t,dur:fuel?12:10,ids:[n.id],kind:fuel?'fuelk':'poik',txt:short,log:nm(n.id)+': '+n.text});});
(D.la||[]).forEach(h=>EV.push(h.k==='entry'?{t:h.t,dur:8,ids:[h.id],kind:'hold',txt:'✋ wait: oncoming traffic on the road',log:nm(h.id)+' waits at the entrance: oncoming vehicles are on the one-lane road (fair turns)',say:'Please wait at the entrance. Oncoming traffic is on the one-lane road.'}
  :{t:h.t,dur:10,ids:[h.id],kind:'yield',txt:'✋ waiting in pull-out: one-lane stretch ahead',log:nm(h.id)+' waits in pull-out #'+h.po+' before a one-lane stretch with oncoming traffic (look-ahead)',say:'One-lane stretch ahead with oncoming traffic. Wait in pull-out '+h.po+' now.'}));
(D.ab||[]).forEach(a=>EV.push({queue_jump:{t:a.t,dur:8,ids:[a.id],kind:'yield',txt:'🚑 ambulance to the front',log:nm(a.id)+' moves to the front of the entrance queue',say:'Ambulance moving to the front. Please let it go first.'},
  entry_hold:{t:a.t,dur:8,ids:[a.id],kind:'hold',txt:'🚑 hold: ambulance coming',log:nm(a.id)+' holds at the entrance: an ambulance is coming',say:'Ambulance coming. Please wait at the entrance.'},
  make_way:{t:a.t,dur:10,ids:[a.id],kind:'yield',txt:'🚑 pulling in for the ambulance',log:nm(a.id)+' pulls into pull-out #'+a.po+' to let the ambulance ('+a.d+' m behind) pass',say:'Ambulance behind you, '+a.d+' metres. Pull into the next pull-out and let it pass.'},
  oncoming_wait:{t:a.t,dur:10,ids:[a.id],kind:'yield',txt:'🚑 waiting for the ambulance',log:nm(a.id)+' waits in pull-out #'+a.po+' for the ambulance coming towards it ('+a.d+' m)',say:'Ambulance coming towards you, '+a.d+' metres away. Pull into the pull-out ahead and wait.'}}[a.k]));
(D.rt||[]).forEach(r=>EV.push({t:r.t,dur:15,ids:[r.id],kind:'div',txt:'↪ other route is faster',log:nm(r.id)+' takes the other route: about '+r.m+' min faster than waiting',say:'Long wait ahead. The other route is about '+r.m+' minutes faster. Take it.'}));
D.holds.forEach(h=>EV.push({t:h.t,dur:6,ids:[h.id],kind:'hold',txt:'✋ wait: vehicle coming',log:nm(h.id)+' is told to wait at the entrance'}));
EV.sort((a,b)=>a.t-b.t);
// ---------- vehicle state at time T ----------
function st(v,t){const i=(t-v.t0)/D.dt; if(i<0)return null; const n=v.p.length; if(i>n-1+0.999){ if(v.s[n-1]==='x'){const k=t-(v.t0+(n-1)*D.dt); return k<22?{pos:v.p[n-1],s:'x',k}:null;} return null;}
  const a=Math.min(Math.floor(i),n-1), b=Math.min(a+1,n-1), f=Math.min(i-a,1);
  const s=v.s[a]; if(s==='x'){return {pos:v.p[a],s:'x',k:t-(v.t0+a*D.dt)};}
  return {pos:v.p[a]+(v.p[b]-v.p[a])*f,s,r:v.r[a]==='1'};}
// ---------- drawing ----------
const COL={car:'#2f7de1',two_wheeler:'#7b4bd6',truck:'#e0a21b',bus:'#2c9a5d',ambulance:'#ffffff'};
function rr(x,y,w,h,r){cx.beginPath();cx.moveTo(x+r,y);cx.arcTo(x+w,y,x+w,y+h,r);cx.arcTo(x+w,y+h,x,y+h,r);cx.arcTo(x,y+h,x,y,r);cx.arcTo(x,y,x+w,y,r);cx.closePath();}
function wheel(x,y,r){cx.fillStyle='#222';cx.beginPath();cx.arc(x,y,r,0,7);cx.fill();cx.fillStyle='#999';cx.beginPath();cx.arc(x,y,r*.4,0,7);cx.fill();}
function vehicle(type,up,alpha){ // local frame: facing +x, wheels at y=0
  cx.globalAlpha=alpha; cx.lineWidth=1.2; cx.strokeStyle='#333';
  const tint=up?'#2a78d6':'#c8501e';
  if(type==='two_wheeler'){wheel(-7,0,3.4);wheel(7,0,3.4);cx.strokeStyle=COL.two_wheeler;cx.lineWidth=2.5;cx.beginPath();cx.moveTo(-7,-1);cx.lineTo(0,-6);cx.lineTo(7,-1);cx.stroke();
    cx.fillStyle=tint;cx.beginPath();cx.arc(-1,-12,3.5,0,7);cx.fill();cx.fillRect(-3,-9,4,5);}
  else if(type==='truck'){cx.fillStyle='#8d8f94';rr(-19,-15,26,13,2);cx.fill();cx.stroke();cx.fillStyle=COL.truck;rr(8,-13,11,11,3);cx.fill();cx.stroke();
    cx.fillStyle='#bfe3ff';cx.fillRect(13,-11,5,4);cx.fillStyle=tint;cx.fillRect(-19,-6,26,2);wheel(-13,0,3.6);wheel(-4,0,3.6);wheel(13,0,3.6);}
  else if(type==='bus'){cx.fillStyle=COL.bus;rr(-20,-15,40,13,4);cx.fill();cx.stroke();cx.fillStyle='#d8f0ff';for(let i=0;i<5;i++)cx.fillRect(-16+i*7,-12,5,4);cx.fillRect(15,-12,4,6);
    cx.fillStyle=tint;cx.fillRect(-20,-6,40,2);wheel(-12,0,3.6);wheel(12,0,3.6);}
  else if(type==='ambulance'){cx.fillStyle='#fff';rr(-15,-14,30,12,3);cx.fill();cx.stroke();cx.fillStyle='#d62828';cx.fillRect(-6,-12,4,8);cx.fillRect(-8,-10,8,4);cx.fillRect(-15,-5,30,2);
    cx.fillStyle='#bfe3ff';cx.fillRect(8,-12,5,4);cx.fillStyle=(Math.floor(T*2)%2)?'#e53935':'#1e88e5';cx.fillRect(-2,-17,5,3);wheel(-9,0,3.4);wheel(9,0,3.4);}
  else {cx.fillStyle=tint;cx.beginPath();cx.moveTo(-13,-3);cx.lineTo(-12,-9);cx.lineTo(-6,-10);cx.lineTo(-2,-15);cx.lineTo(7,-15);cx.lineTo(11,-10);cx.lineTo(14,-9);cx.lineTo(14,-3);cx.closePath();cx.fill();cx.stroke();
    cx.fillStyle='#d8f0ff';cx.fillRect(-1,-13,4,3);cx.fillRect(5,-13,4,3);wheel(-7,-1,3.4);wheel(8,-1,3.4);}
  cx.globalAlpha=1;}
const SC=()=>span<=800?1.7:(span<=2100?1.3:1);
function place(x,lane){ // lane: -1 uphill lane (above), +1 downhill lane (below), +/-2 pull-out bays
  const a=ang(x), off=lane*8*SC(); return {x:X(x)-Math.sin(a)*off, y:Y(x)+Math.cos(a)*off, a};}
let used=[];function bubble(x,y,txt,kind){cx.font='600 12px Inter,system-ui';const w=cx.measureText(txt).width+14;let bx=Math.min(Math.max(x-w/2,4),W-w-4),by=y-44;
  while(used.some(u=>bx<u[0]+u[2]&&bx+w>u[0]&&Math.abs(by-u[1])<22))by-=24; if(by<24){by=y+30;while(used.some(u=>bx<u[0]+u[2]&&bx+w>u[0]&&Math.abs(by-u[1])<22))by+=24;} used.push([bx,by,w]);
  const tip=by<y?[by+20,by+28]:[by,by-8];
  const c={fuelk:['#ffe9d6','#d9480f'],poik:['#e3f6f3','#0b7a6d'],warn:['#fff5dc','#d4a017'],yield:['#e6f2ea','#1f7a4d'],near:['#fff1e6','#e07b1a'],stuck:['#fde9e7','#c62828'],crash:['#c62828','#7f0000'],div:['#e8f0ff','#2a78d6'],hold:['#f1f1f1','#666'],info:['#f3ecff','#7b4bd6']}[kind]||['#fff','#999'];
  cx.fillStyle=c[0];cx.strokeStyle=c[1];cx.lineWidth=1.5;rr(bx,by,w,20,9);cx.fill();cx.stroke();cx.beginPath();cx.moveTo(x-5,tip[0]);cx.lineTo(x,tip[1]);cx.lineTo(x+5,tip[0]);cx.fill();
  cx.fillStyle=kind==='crash'?'#fff':'#222';cx.fillText(txt,bx+7,by+14);}
function draw(){
  zrange(); cx.clearRect(0,0,W,H);
  const g=cx.createLinearGradient(0,0,0,H);g.addColorStop(0,'#dff0ff');g.addColorStop(1,'#f7fbff');cx.fillStyle=g;cx.fillRect(0,0,W,H);
  const x0=ctr-span/2, x1=ctr+span/2, step=span/600;
  // hill
  cx.fillStyle='#cfe5c1';cx.beginPath();cx.moveTo(X(Math.max(0,x0)),H);for(let x=Math.max(0,x0);x<=Math.min(L,x1);x+=step)cx.lineTo(X(x),Y(x)+14);cx.lineTo(X(Math.min(L,x1)),H);cx.fill();
  // other route branches at both ends
  cx.setLineDash([7,6]);cx.strokeStyle='#a07850';cx.lineWidth=7;
  [[0,-1],[L,1]].forEach(([e,sg])=>{if(e<x0-50||e>x1+50)return;const ex=X(e),ey=Y(e);cx.beginPath();cx.moveTo(ex,ey);cx.quadraticCurveTo(ex+sg*40,ey+60,ex+sg*95,H-18);cx.stroke();
    cx.save();cx.setLineDash([]);cx.fillStyle='#7a5530';cx.font='600 11px Inter,system-ui';cx.fillText('other route',ex+sg*(sg<0?95:40)-(sg<0?10:0),H-24);cx.restore();});
  cx.setLineDash([]);
  // road
  cx.lineCap='round';cx.strokeStyle='#5b5e63';cx.lineWidth=20;cx.beginPath();for(let x=Math.max(0,x0);x<=Math.min(L,x1);x+=step)(x===Math.max(0,x0)?cx.moveTo(X(x),Y(x)):cx.lineTo(X(x),Y(x)));cx.stroke();
  cx.strokeStyle='rgba(214,40,40,.5)';cx.lineWidth=20;cx.lineCap='butt';
  D.blind.forEach(([a,b])=>{a=O(a);b=O(b);if(a>b)[a,b]=[b,a];if(b<x0||a>x1)return;cx.beginPath();for(let x=Math.max(a,x0);x<=Math.min(b,x1);x+=step)(x===Math.max(a,x0)?cx.moveTo(X(x),Y(x)):cx.lineTo(X(x),Y(x)));cx.stroke();});
  cx.strokeStyle='#fff';cx.lineWidth=1.5;cx.setLineDash([8,8]);cx.beginPath();for(let x=Math.max(0,x0);x<=Math.min(L,x1);x+=step)(x===Math.max(0,x0)?cx.moveTo(X(x),Y(x)):cx.lineTo(X(x),Y(x)));cx.stroke();cx.setLineDash([]);
  // pull-outs, hairpins, roadside units
  D.po.forEach(p=>{const m=O((p.a+p.b)/2);if(m<x0||m>x1)return;const lane=(p.left_of==UP)?-2.6:2.6, q=place(m,lane);cx.save();cx.translate(q.x,q.y);cx.rotate(q.a);
    cx.fillStyle='#7cc48d';cx.strokeStyle='#1f7a4d';cx.lineWidth=1.2;const w=Math.max(16,(p.b-p.a)/span*(W-2*PADX));rr(-w/2,-6,w,12,4);cx.fill();cx.stroke();cx.restore();});
  D.hp.forEach(h=>{const m=O(h);if(m<x0||m>x1)return;const q=place(m,0);cx.fillStyle='#444';cx.font='700 11px Inter,system-ui';cx.fillText('↺',q.x-4,q.y+32);});
  D.rsu.forEach(r=>{const m=O(r);if(m<x0||m>x1)return;const q=place(m,-3.4);cx.strokeStyle='#555';cx.lineWidth=2;cx.beginPath();cx.moveTo(q.x,q.y);cx.lineTo(q.x,q.y-22);cx.stroke();
    cx.strokeStyle='rgba(42,120,214,.7)';for(let i=1;i<=2;i++){cx.beginPath();cx.arc(q.x,q.y-22,5*i+(T*3%5),-2.4,-0.7);cx.stroke();}});
  // fuel stations and tourist places
  (D.pois||[]).forEach(p=>{const m=O(p.s);if(m<x0||m>x1)return;const q=place(m,-4.2);cx.font='16px system-ui';
    cx.fillText(p.cat==='fuel'?'⛽':'📍',q.x-8,q.y-4);if(span<=2100){cx.font='10px Inter,system-ui';cx.fillStyle='#0b5d52';cx.fillText(p.name.slice(0,26),q.x+10,q.y-8);}});
  // vehicles
  const pos={}, qcount={b:0,t:0};
  D.veh.forEach(v=>{const s=st(v,T);if(!s)return;const up=v.dir==UP;let px,py,a,alpha=1;
    if(s.s==='q'||s.s==='x'){const bottom=(O(s.pos)<L/2), k=bottom?qcount.b++:qcount.t++;const ex=X(bottom?0:L),ey=Y(bottom?0:L), sg=bottom?-1:1;
      if(s.s==='x'){const f=Math.min(s.k/20,1);px=ex+sg*(20+75*f)+sg*0;py=ey+(H-30-ey)*f;a=bottom?Math.PI*0.75:Math.PI*0.25;alpha=1-f*0.6;}
      else{px=ex+sg*(28+k*34);py=ey+4;a=0;}
      if(px<-30||px>W+30)return;cx.save();cx.translate(px,py);cx.rotate(a);cx.scale(SC(),SC());if(!up&&s.s!=='x')cx.scale(-1,1);if(s.s==='x'&&bottom)cx.scale(-1,1);vehicle(v.type,up,alpha);cx.restore();pos[v.id]=[px,py];return;}
    const x=O(s.pos);if(x<x0-30||x>x1+30)return;const lane=(s.s==='i')?(up?-2.6:2.6):(up?-1:1);const q=place(x,lane);
    cx.save();cx.translate(q.x,q.y);cx.rotate(q.a);cx.scale(SC(),SC());if(!up)cx.scale(-1,1);vehicle(v.type,up,1);cx.restore();pos[v.id]=[q.x,q.y-(SC()-1)*14];
    if(s.r){cx.fillStyle='#1f7a4d';cx.font='700 11px Inter,system-ui';cx.fillText('◀ reversing',q.x-30,q.y+(up?-26:34)*SC());}
    if(span<=2100){cx.fillStyle='#333';cx.font='10px Inter,system-ui';cx.fillText('#'+v.id,q.x-6,q.y+(up?-20:28)*SC());}});
  // bubbles for active events
  let lastEv=null; used=[];
  EV.forEach(e=>{if(T<e.t||T>e.t+e.dur)return;lastEv=e;const p=e.ids.map(i=>pos[i]).filter(Boolean);if(!p.length)return;
    const mx=p.reduce((s,q)=>s+q[0],0)/p.length,my=Math.min(...p.map(q=>q[1]));bubble(mx,my,e.txt,e.kind);
    if(e.kind==='crash'){cx.strokeStyle='#c62828';cx.lineWidth=3;cx.beginPath();cx.arc(mx,my,16+6*Math.sin(T*6),0,7);cx.stroke();}});
  // header text
  cx.fillStyle='#1b3d33';cx.font='700 13px Inter,system-ui';cx.fillText('⬅ bottom (uphill start)',8,18);const tx='top (downhill start) ➡';cx.fillText(tx,W-cx.measureText(tx).width-8,18);
  cx.font='11px Inter,system-ui';cx.fillStyle='#555';cx.fillText('red road = blind stretch · green bays = pull-outs · ↺ hairpin'+(D.rsu.length?' · 📡 roadside unit':'')+((D.pois||[]).length?' · ⛽ fuel · 📍 place':'')+' · blue = uphill, orange = downhill',8,H-6);
  // log
  const past=EV.filter(e=>e.t<=T);const RANK={crash:7,stuck:6,fuelk:5,div:5,near:4,yield:3,warn:2,hold:1,poik:1,info:0};
  const rec=past.filter(e=>T-e.t<10);const le=rec.length?rec.reduce((a,b)=>RANK[b.kind]>=RANK[a.kind]?b:a):past[past.length-1];document.getElementById('log').textContent=le?(fmt(le.t)+'  '+le.log):'Press Play. Vehicles enter from both ends.';
}
function fmt(t){t=Math.max(0,Math.round(t));return Math.floor(t/60)+':'+String(t%60).padStart(2,'0');}
function followTarget(){if(!follow||span>=L)return;const live=EV.filter(e=>e.t<=T&&T<=e.t+e.dur);let id=null;if(live.length)id=live[live.length-1].ids[0];
  else{const act=D.veh.map(v=>[v,st(v,T)]).filter(([v,s])=>s&&s.s!=='q'&&s.s!=='x');if(act.length)id=act[0][0].id;}
  if(id==null)return;const s=st(vt[id],T);if(!s)return;const x=(s.s==='q'||s.s==='x')?(O(s.pos)<L/2?0:L):O(s.pos);ctr+= (Math.min(Math.max(x,span/2),L-span/2)-ctr)*0.08;}
function clamp(){ctr=Math.min(Math.max(ctr,span/2-PADX),L-span/2+PADX);if(span>=L)ctr=L/2;}
let spoken=new Set();
const SAY={crash:e=>'Collision ahead. Do not move.',stuck:e=>'Vehicles stuck face to face. Hold your position.',near:e=>'Close call. Slow down.',
  warn:e=>D.v2v&&e.txt.startsWith('⚠')?'Vehicle coming, '+e.txt.match(/\d+/)[0]+' metres ahead. Slow down.':null,yield:e=>'Give way. Pull into the pull-out.',
  div:e=>'Long jam. Take the other route.',fuelk:e=>e.log.split(': ').slice(1).join(': ').split('.')[0]+'.'};
function voiceTick(T0,T1){if(!document.getElementById('voi').checked||!('speechSynthesis' in window))return;
  EV.forEach((e,i)=>{if(e.t>T0&&e.t<=T1&&!spoken.has(i)){spoken.add(i);const s=e.say||(SAY[e.kind]?SAY[e.kind](e):null);
    if(s&&speechSynthesis.pending===false){const u=new SpeechSynthesisUtterance(s);u.lang='en-IN';speechSynthesis.speak(u);}}});}
function loop(now){const dt=(now-last)/1000;last=now;if(playing){const T0=T;T=Math.min(T+dt*speed,D.tend);voiceTick(T0,T);}tr.value=T;if(playing){if(T>=D.tend){playing=false;pb.textContent='▶ Play';}}
  followTarget();clamp();document.getElementById('clock').textContent=fmt(T)+' / '+fmt(D.tend);draw();requestAnimationFrame(loop);}
const pb=document.getElementById('play');pb.onclick=()=>{if(T>=D.tend)T=0;playing=!playing;pb.textContent=playing?'⏸ Pause':'▶ Play';};
document.getElementById('spd').onchange=e=>speed=+e.target.value;tr.oninput=e=>{T=+e.target.value;spoken=new Set();};
document.getElementById('fol').onchange=e=>follow=e.target.checked;
document.querySelectorAll('.z').forEach(b=>b.onclick=()=>{document.querySelectorAll('.z').forEach(c=>c.classList.remove('on'));b.classList.add('on');span=+b.dataset.z===1?L:Math.min(L,+b.dataset.z);});
let drag=null;cv.onmousedown=e=>{drag=[e.clientX,ctr];};addEventListener('mouseup',()=>drag=null);
addEventListener('mousemove',e=>{if(!drag)return;ctr=drag[1]-(e.clientX-drag[0])/(W-2*PADX)*span;document.getElementById('fol').checked=follow=false;});
window.__seek=t=>{T=t;}; window.__zoom=z=>{span=Math.min(L,z);};
requestAnimationFrame(loop);
</script></body></html>"""
