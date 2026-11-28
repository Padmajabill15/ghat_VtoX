import sys, json
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from ghat.sim_road import load_road
R=Path(sys.argv[1]); d=R/"outputs/agumbe_v30"
road=load_road(d,verbose=False); po=pd.read_csv(d/"pullouts.csv"); hp=pd.read_csv(d/"hairpins.csv")
res=json.load(open("res.json")); rsu=res["rsu"]; df=road.df
UP,DN,INK,MUT,GRID="#2a78d6","#c8501e","#222","#777","#e6e6e6"
plt.rcParams.update({"font.size":10,"axes.edgecolor":"#bbb","axes.spines.top":False,"axes.spines.right":False,
 "axes.grid":True,"grid.color":GRID,"grid.linewidth":0.6,"axes.titleweight":"bold","axes.titlesize":11,"figure.dpi":150})
MEET=2920.6
km=df.s_m/1000; z=df.z_m
def shade_blind(ax,y0,y1):
    b=df.blind.to_numpy(); s=df.s_m.to_numpy(); i=0
    while i<len(b):
        if b[i]:
            j=i
            while j<len(b) and b[j]: j+=1
            ax.axvspan(s[i]/1000,s[min(j,len(s)-1)]/1000,color="#f3c9c0",alpha=0.55,lw=0,zorder=0); i=j
        else: i+=1
# 1 elevation profile
fig,ax=plt.subplots(figsize=(8,3.6))
shade_blind(ax,0,1)
ax.plot(km,z,color=INK,lw=2,zorder=3)
for r in hp.itertuples(): ax.axvline((r.s_start_m+r.s_end_m)/2000,color=MUT,lw=0.6,ls=":",zorder=1)
ax.scatter(po.s_mid_m/1000,np.interp(po.s_mid_m,df.s_m,z),marker="s",s=36,color="#1b9e5a",zorder=4,label="pull-out (assumed)")
ax.scatter(np.array(rsu)/1000,np.interp(rsu,df.s_m,z),marker="^",s=48,color="#6b3fa0",zorder=4,label="roadside unit (at hairpin)")
ax.scatter([MEET/1000],[np.interp(MEET,df.s_m,z)],marker="X",s=110,color="#d11",zorder=5,label="meeting point km 2.92")
ax.plot([],[],color="#f3c9c0",lw=8,label="blind stretch"); ax.plot([],[],color=MUT,lw=0.8,ls=":",label="hairpin bend")
ax.set_xlabel("distance along road (km)  — bottom (left) to top (right)"); ax.set_ylabel("height above sea (m)")
ax.set_title("Graph 1. Agumbe ghat: height, blind stretches, hairpins, pull-outs and roadside units")
ax.legend(fontsize=7.5,loc="upper left",frameon=False,ncol=2); fig.tight_layout(); fig.savefig("g1_profile.png"); plt.close()
# 2 map with alert radius
x=(df.x-df.x.min())/1000; y=(df.y-df.y.min())/1000
fig,ax=plt.subplots(figsize=(6.4,6.4))
ax.plot(x,y,color="#b9b8b2",lw=2.2,zorder=1)
b=df.blind.to_numpy(); ax.scatter(x[b],y[b],s=4,color="#e07a62",alpha=0.6,zorder=2,label="blind stretch")
def xy(s): return np.interp(s,df.s_m,x),np.interp(s,df.s_m,y)
for s in rsu:
    px,py=xy(s); ax.scatter(px,py,marker="^",s=55,color="#6b3fa0",zorder=4)
    ax.add_patch(plt.Circle((px,py),0.3,fill=False,ls="--",lw=0.7,color="#6b3fa0",alpha=0.45))
ax.scatter([],[],marker="^",s=55,color="#6b3fa0",label="roadside unit, 300 m radio circle")
for r in po.itertuples():
    px,py=xy(r.s_mid_m); ax.scatter(px,py,marker="s",s=30,color="#1b9e5a",zorder=3)
ax.scatter([],[],marker="s",s=30,color="#1b9e5a",label="pull-out (assumed)")
mx,my=xy(MEET); ax.add_patch(plt.Circle((mx,my),0.2,color="#d11",alpha=0.10,zorder=0))
ax.add_patch(plt.Circle((mx,my),0.2,fill=False,color="#d11",lw=1.3,zorder=5))
ax.scatter(mx,my,marker="X",s=110,color="#d11",zorder=6,label="meeting point (200 m alert radius)")
ax.annotate("BOTTOM\n(truck starts)",xy(0),fontsize=8,color=UP,xytext=(8,-18),textcoords="offset points")
ax.annotate("TOP\n(ambulance starts)",xy(road.length),fontsize=8,color=DN,xytext=(-30,8),textcoords="offset points")
ax.set_aspect("equal"); ax.set_xlabel("km east"); ax.set_ylabel("km north")
ax.set_title("Graph 2. Road map with alert radius"); ax.legend(fontsize=7.5,loc="lower right",frameon=True)
fig.tight_layout(); fig.savefig("g2_map.png"); plt.close()
# 3 time-space
fig,axs=plt.subplots(1,2,figsize=(9,3.8),sharey=True)
for ax,tag,tt in [(axs[0],"no_warning_200","No warning: collision"),(axs[1],"v2v_rsu_200","V2V + roadside units, 200 m warning")]:
    tr=pd.read_csv(f"track_{tag}.csv"); shade_blind(ax,0,1) if False else None
    for vid,c,lab in [(0,UP,"truck (uphill)"),(1,DN,"ambulance (downhill)")]:
        g=tr[tr.vid==vid]; ax.plot(g.t/60,g.pos/1000,color=c,lw=2,label=lab)
    m=pd.read_csv(f"meet_{tag}.csv").iloc[0]
    tc=m.t_contact if pd.notna(m.t_contact) else m.t
    ax.scatter([tc/60],[m.s_m/1000],marker="X" if m.collision else "o",s=90,color="#d11" if m.collision else "#1b9e5a",zorder=5,
               label="collision" if m.collision else "warning sent (198 m apart)")
    ax.axhline(MEET/1000,color=MUT,lw=0.6,ls=":")
    ax.set_title(tt); ax.set_xlabel("time (minutes)"); ax.set_xlim(0,50); ax.legend(fontsize=7.5,frameon=False,loc="lower right")
axs[0].set_ylabel("position (km from bottom)")
fig.suptitle("Graph 3. Where each vehicle is over time (flat line = stopped / waiting)",fontweight="bold",fontsize=11)
fig.tight_layout(); fig.savefig("g3_timespace.png"); plt.close()
# 4 speed
fig,axs=plt.subplots(2,1,figsize=(8,5),sharex=True)
for ax,tag,tt in [(axs[0],"no_warning_200","No warning"),(axs[1],"v2v_rsu_200","V2V + roadside units (200 m warning)")]:
    tr=pd.read_csv(f"track_{tag}.csv")
    for vid,c,lab in [(0,UP,"truck (uphill)"),(1,DN,"ambulance (downhill)")]:
        g=tr[tr.vid==vid].sort_values("t"); v=pd.Series(np.abs(np.gradient(g.pos,g.t))*3.6).rolling(20,center=True,min_periods=1).mean().to_numpy()
        ax.plot(g.t/60,v,color=c,lw=1.6,label=lab)
    m=pd.read_csv(f"meet_{tag}.csv").iloc[0]; ax.axvline(m.t/60,color="#d11",lw=0.8,ls="--")
    ax.set_title(tt,loc="left"); ax.set_ylabel("speed (km/h)"); ax.set_ylim(0,35); ax.legend(fontsize=7.5,frameon=False,loc="upper right")
axs[1].set_xlabel("time (minutes)"); axs[1].set_xlim(0,48)
fig.suptitle("Graph 4. Speed, 10 s average (red line = they detect each other)",fontweight="bold",fontsize=11)
fig.tight_layout(); fig.savefig("g4_speed.png"); plt.close()
# 5 gap
fig,ax=plt.subplots(figsize=(8,3.6))
for tag,c,lab in [("no_warning_200","#999","No warning"),("v2v_rsu_0","#e0a030","V2V+RSU, no minimum (warned at 33 m)"),("v2v_rsu_200","#1b9e5a","V2V+RSU, 200 m minimum warning")]:
    tr=pd.read_csv(f"track_{tag}.csv"); a=tr[tr.vid==0].set_index("t").pos; bb=tr[tr.vid==1].set_index("t").pos
    gap=(bb-a).dropna(); gap=gap[(gap.index>790)&(gap.index<860)]
    ax.plot(gap.index/60,gap.clip(lower=0),color=c,lw=2,label=lab)
ax.axhline(200,color="#6b3fa0",ls="--",lw=0.9); ax.text(13.17,206,"200 m alert radius",fontsize=8,color="#6b3fa0")
ax.axhline(45.9,color="#d11",ls="--",lw=0.9); ax.text(13.17,52,"46 m: distance both need to stop",fontsize=8,color="#d11")
ax.set_xlabel("time (minutes)"); ax.set_ylabel("gap between truck and ambulance (m)"); ax.set_ylim(0,420); ax.set_xlim(13.15,14.3)
ax.annotate("collision (no warning / warned too late)",(13.77,0),xytext=(13.85,120),fontsize=8,color="#d11",arrowprops=dict(arrowstyle="->",color="#d11",lw=0.8))
ax.annotate("both stopped 5 m apart, no contact",(14.05,5),xytext=(13.95,60),fontsize=8,color="#1b9e5a",arrowprops=dict(arrowstyle="->",color="#1b9e5a",lw=0.8))
ax.set_title("Graph 5. Gap between the two vehicles as they approach the bend"); ax.legend(fontsize=7.5,frameon=False,loc="upper right")
fig.tight_layout(); fig.savefig("g5_gap.png"); plt.close()
# 6 comparison
rows=[("No warning","no_warning_200"),("Cautious drivers","cautious_200"),("V2V only\n(200 m min.)","v2v_no_rsu_200"),("V2V + roadside\n(200 m min.)","v2v_rsu_200"),("V2V + roadside\n(no min.)","v2v_rsu_0")]
fig,axs=plt.subplots(1,2,figsize=(9,3.6))
lab=[r[0] for r in rows]; col=[res[r[1]]["summ"]["collisions"] for r in rows]; wt=[res[r[1]]["summ"]["mean_wait_s"]/60 for r in rows]
cc=["#d11" if c else "#1b9e5a" for c in col]
axs[0].bar(lab,[1]*len(lab),color=cc,width=0.6)
for i,c in enumerate(col): axs[0].text(i,0.5,"COLLISION" if c else "SAFE",ha="center",va="center",color="white",fontsize=8,fontweight="bold",rotation=90)
axs[0].set_yticks([]); axs[0].set_title("Outcome"); axs[0].tick_params(axis="x",labelsize=7.5); axs[0].grid(False)
axs[1].bar(lab,wt,color="#5b7fa6",width=0.6)
for i,w in enumerate(wt): axs[1].text(i,w+0.2,f"{w:.1f}",ha="center",fontsize=8)
axs[1].set_ylabel("average extra wait (minutes)"); axs[1].set_title("Delay"); axs[1].tick_params(axis="x",labelsize=7.5)
fig.suptitle("Graph 6. Same two vehicles, five warning set-ups",fontweight="bold",fontsize=11)
fig.tight_layout(); fig.savefig("g6_compare.png"); plt.close()
print("done")
