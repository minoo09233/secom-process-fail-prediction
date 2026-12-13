import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
X = pd.read_csv(sys.argv[1], sep=r"\s+", header=None); X.columns=[f"S{i:03d}" for i in range(X.shape[1])]
lab = pd.read_csv(sys.argv[2], sep=" ", header=None, names=["y","dt"], quotechar='"')
y=(lab.y==1).astype(int).values; ts=pd.to_datetime(lab.dt, format="%d/%m/%Y %H:%M:%S")
out=sys.argv[3]; o=np.argsort(ts.values); s=X["S059"].values[o]; yy=y[o]
DARK="#14213D"; BODY="#4A5568"; BLUE="#2F6FED"; ORANGE="#E8833A"; BG="#FBFBF8"; GRID="#E3E4E0"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":15,"axes.edgecolor":GRID,"axes.labelcolor":BODY,"xtick.color":BODY,"ytick.color":BODY})
fig,ax=plt.subplots(figsize=(14,5.6),facecolor=BG); ax.set_facecolor(BG)
cp=333
ax.axvspan(0,cp,color="#EEF2FB",zorder=0)
idx=np.arange(len(s))
ax.scatter(idx[yy==0],s[yy==0],s=9,color="#9AA3B2",label="Pass",zorder=2)
ax.scatter(idx[yy==1],s[yy==1],s=40,marker="x",color=ORANGE,linewidths=2,label="Fail",zorder=3)
ax.axvline(cp,color=BLUE,lw=2,ls="--",zorder=1)
ax.text(cp+12,140,"Process change\n~2008-08-20",color=BLUE,fontsize=15,va="top")
ax.text(cp/2,140,"Fail rate 14.4%",ha="center",va="top",color=DARK,fontsize=16,fontweight="bold")
ax.text(cp+(len(s)-cp)/2+150,140,"Fail rate 4.5%",ha="center",va="top",color=DARK,fontsize=16,fontweight="bold")
ax.set_ylim(-40,150); ax.set_xlim(-10,len(s)+10)
ax.set_xlabel("Production order (time)"); ax.set_ylabel("Sensor S059 value")
ax.legend(loc="lower right",frameon=False); ax.grid(axis="y",color=GRID); [ax.spines[k].set_visible(False) for k in ["top","right"]]
fig.tight_layout(); fig.savefig(f"{out}/spc_shift.png",dpi=130,facecolor=BG); plt.close(fig)
# monthly fail rate
m=pd.DataFrame({"m":ts.dt.strftime("%Y-%m"),"y":y}).groupby("m")["y"].agg(["count","mean"])
fig,ax=plt.subplots(figsize=(8,5.6),facecolor=BG); ax.set_facecolor(BG)
labels=["Jul","Aug","Sep","Oct"]; vals=(m["mean"]*100).values
bars=ax.bar(labels,vals,color=[ORANGE,ORANGE,"#9AA3B2","#9AA3B2"],width=0.6)
for b,v,c in zip(bars,vals,m["count"].values):
    ax.text(b.get_x()+b.get_width()/2,v+0.6,f"{v:.1f}%",ha="center",color=DARK,fontsize=17,fontweight="bold")
    ax.text(b.get_x()+b.get_width()/2,-2.4,f"n={c}",ha="center",color=BODY,fontsize=13)
ax.set_ylim(-3.5,26); ax.set_yticks([]); [ax.spines[k].set_visible(False) for k in ["top","right","left"]]
ax.set_title("Monthly fail rate, 2008",color=DARK,fontsize=17,loc="left")
fig.tight_layout(); fig.savefig(f"{out}/monthly_fail.png",dpi=130,facecolor=BG); plt.close(fig)
print(m)
