"""Draw the figures of the beta papers from docs/beta/data/*.csv. Usage: python make_figures.py [en]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib, matplotlib.font_manager; matplotlib.use("pdf")
import matplotlib.pyplot as plt
from scipy.stats import beta
JA="en" not in sys.argv[1:]; T=lambda ja,en: ja if JA else en
H=Path(__file__).resolve().parent; D=H.parent/"data"
BLUE,ORANGE,AQUA,INK,SUB,GRID="#257de0","#f47230","#00b894","#191919","#666666","#e3e3e3"
plt.rcParams.update({"font.family":next([f.name] for f in matplotlib.font_manager.fontManager.ttflist if f.name in ("Yu Gothic","Noto Sans CJK JP","Hiragino Sans")),"font.size":8,"axes.edgecolor":"#9a9a9a","axes.labelcolor":INK,"xtick.color":SUB,"ytick.color":INK,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,"pdf.fonttype":42,"axes.titlesize":8.5,"axes.titleweight":"bold","axes.titlelocation":"left"})
def save(f,n): f.savefig(H/(n if JA else n.replace(".pdf","-en.pdf")),metadata={"CreationDate":None}); plt.close(f)
def cp(k,n): return 100*beta.ppf(.025,k,n-k+1),100*(beta.ppf(.975,k+1,n-k) if k<n else 1)

# 1 classification coverage: per batch and pooled
c=pd.read_csv(D/"classification-coverage.csv"); p=pd.read_csv(D/"classification-pooled.csv"); p=p[p.condition=="all"]
f,ax=plt.subplots(1,4,figsize=(7.0,1.95),sharex=True,sharey=True,layout="constrained")
names=["0.4.1b2 formal","0.4.1b2 follow-up","0.4.1b3 formal","0.4.1b4 formal"]; lab=[T("b2 正式","b2 formal"),T("b2 追加","b2 follow-up"),T("b3 正式","b3 formal"),T("b4 正式","b4 formal"),T("4回の合算","4 runs pooled")]
for a,m in zip(ax,["F1","Accuracy","Precision","Recall"]):
    a.axvline(95,color=INK,lw=.8,ls=(0,(3,2)))
    rows=[c[(c.batch=="main")&(c.version==v)&(c.metric==m)].iloc[0] for v in names]+[p[p.metric==m].iloc[0]]
    for i,r in enumerate(rows):
        lo,hi=cp(r.covered,r.n); col=ORANGE if i==4 else BLUE
        a.plot([lo,hi],[i,i],color=col,lw=1.6,solid_capstyle="round"); a.plot(100*r.covered/r.n,i,"o" if i<4 else "D",ms=5.5,color=col,mec="white",mew=.8)
    a.set_title(m+(T("（主指標）"," (primary)") if m=="F1" else "")); a.set_xlim(86,100); a.set_xticks([88,92,96,100]); a.grid(axis="x",color=GRID,lw=.5); a.set_axisbelow(True); a.set_xlabel(T("真値の被覆率 [%]","Coverage of true value [%]")); a.tick_params(length=0)
ax[0].set_yticks(range(5),lab); ax[0].set_ylim(4.6,-.6); save(f,"classification-coverage.pdf")

# 2 one-step forecast interval: coverage and mean width before/after, two commands x two batches
s=pd.read_csv(D/"forecast-intervals.csv"); key=[("0.4.1b3 formal","forecast-series"),("0.4.1b4 formal","forecast-series"),("0.4.1b3 formal","backtest-series"),("0.4.1b4 formal","backtest-series")]
R=[s[(s.version==v)&(s.command==k)].iloc[0] for v,k in key]
f,ax=plt.subplots(1,3,figsize=(7.0,1.95),sharey=True,layout="constrained")
for a,(col,t,sc,fmt) in zip(ax,[("coverage",T("平均被覆率 [%]","Mean coverage [%]"),100,"%.1f"),("width",T("平均区間幅","Mean interval width"),1,"%.2f"),("interval_score",T("Interval Score（小さいほど良い）","Interval Score (lower is better)"),1,"%.2f")]):
    for i,r in enumerate(R):
        o,n=sc*r[col+"_previous"],sc*r[col+"_corrected"]
        a.plot([o,n],[i,i],color="#c4c4c4",lw=1.2,zorder=1); a.plot(o,i,"o",ms=5.5,color=BLUE,mec="white",mew=.8,label=T("補正前","Before") if i==0 else None); a.plot(n,i,"D",ms=5.5,color=ORANGE,mec="white",mew=.8,label=T("補正後","After") if i==0 else None)
        for x,y,left in((o,n,o<n),(n,o,n<=o)): a.annotate(fmt%x,(x,i),xytext=(-6 if left else 6,0),textcoords="offset points",ha="right" if left else "left",va="center",fontsize=7,color=SUB)
    a.set_title(t); a.grid(axis="x",color=GRID,lw=.5); a.set_axisbelow(True); a.tick_params(length=0); a.margins(x=.28)
ax[0].axvline(95,color=INK,lw=.8,ls=(0,(3,2))); ax[0].set_xlim(89.5,98.8); ax[1].set_xlim(3.2,5.5); ax[2].set_xlim(4.9,5.8)
ax[0].set_yticks(range(4),[T("b3 1分割（73系列）","b3 single split (73 series)"),T("b4 1分割（73系列）","b4 single split (73 series)"),T("b3 起点移動（45系列）","b3 rolling origin (45 series)"),T("b4 起点移動（45系列）","b4 rolling origin (45 series)")]); ax[0].set_ylim(3.6,-.6)
f.legend(*ax[0].get_legend_handles_labels(),loc="outside upper right",ncols=2,frameon=False,fontsize=7.5); save(f,"forecast-intervals.pdf")

# 3 exact/simulated expected coverage against number of calibration residuals
n=np.arange(8,401); r=np.maximum(1,(n+1)//40); new=100*(1-2*r/(n+1)); o=pd.read_csv(D/"order-statistic-coverage.csv"); o=o[o.calibration_rows<=400]
f,a=plt.subplots(figsize=(3.4,2.25),layout="constrained"); a.axhline(95,color=INK,lw=.8,ls=(0,(3,2))); a.axvspan(8,39,color="#f1f1f1",lw=0)
a.plot(n,new,color=ORANGE,lw=1.6); a.plot(o.calibration_rows,100*o.expected_coverage_previous,"o-",color=BLUE,lw=1.4,ms=4,mec="white",mew=.6)
a.set_xscale("log"); a.set_xlim(10,400); a.set_ylim(84,98.5); a.set_xticks([10,20,39,60,120,200,400],["10","20","39","60","120","200","400"]); a.minorticks_off()
a.set_xlabel(T("校正に使う残差の数","Number of calibration residuals")); a.set_ylabel(T("期待される被覆率 [%]","Expected coverage [%]")); a.grid(axis="y",color=GRID,lw=.5); a.set_axisbelow(True); a.tick_params(length=0)
a.text(92,97.1,T("補正後（順序統計量）","After (order statistics)"),fontsize=7.5,color=INK,ha="left"); a.text(68,90.7,T("補正前（経験分位点）","Before (empirical quantiles)"),fontsize=7.5,color=INK); a.text(16.5,84.5,T("最小・最大を使う範囲","min and max used"),fontsize=7,color=SUB); save(f,"order-statistic-coverage.pdf")

# 4 when the assumptions break (blind rounds, coverage in percent; published records and round 2)
rows=[(T("等速が成り立たない（厳密拘束）","Velocity not constant (exact constraint)"),10.0,92.5),(T("位置バイアス（拘束なし）","Position bias (unconstrained)"),34.0,84.0),(T("温度で抵抗が変化（厳密拘束・電流）","Resistance varies with temperature (exact, current)"),42.3,94.0),(T("未申告の系統誤差（拘束なし・電流）","Undeclared systematic error (unconstrained, current)"),18.0,94.5),(T("センサー飽和（拘束なし・電圧）","Sensor saturation (unconstrained, voltage)"),51.2,97.3),(T("温度係数2倍（区分別の近似拘束・電流）","Temperature coefficient doubled (soft by stratum, current)"),85.6,94.8)]
f,a=plt.subplots(figsize=(7.0,2.15),layout="constrained"); a.axvline(95,color=INK,lw=.8,ls=(0,(3,2)))
for i,(t,b,g) in enumerate(rows):
    a.plot([b,g],[i,i],color="#c4c4c4",lw=1.2,zorder=1); a.plot(g,i,"o",ms=6,color=BLUE,mec="white",mew=.8,label=T("同じ方式・基準の条件","Same method, reference condition") if i==0 else None); a.plot(b,i,"D",ms=6,color=ORANGE,mec="white",mew=.8,label=T("前提が崩れた条件","Assumption broken") if i==0 else None)
    a.annotate(f"{b:.1f}",(b,i),xytext=(-7,0),textcoords="offset points",ha="right",va="center",fontsize=7.5,color=SUB)
a.set_yticks(range(len(rows)),[r[0] for r in rows]); a.set_ylim(len(rows)-.4,-.6); a.set_xlim(0,100); a.set_xlabel(T("公称95%区間の被覆率 [%]","Coverage of nominal 95% interval [%]")); a.grid(axis="x",color=GRID,lw=.5); a.set_axisbelow(True); a.tick_params(length=0); f.legend(loc="outside upper right",ncols=2,frameon=False,fontsize=7.5); save(f,"broken-assumptions.pdf")

# 5 data traps: tool F1 against performance on new rows (round 9)
rows=[(T("予測時に分からない列（3問）","Unknown at prediction (3)"),(.915,.923),(.51,.51)),(T("同じ対象の重複（3問）","Duplicated records (3)"),(.977,.987),(.59,.66)),(T("正しく使える強い列 Q15","Valid strong column Q15"),(.981,.981),(.981,.981)),(T("正しく使える強い列 Q22","Valid strong column Q22"),(.966,.966),(.982,.982))]
f,a=plt.subplots(figsize=(3.4,1.9),layout="constrained")
for i,(t,x,y) in enumerate(rows):
    a.plot(y,[i+.12]*2,color=ORANGE,lw=3.2 if y[0]!=y[1] else 0,solid_capstyle="round"); a.plot(x,[i-.12]*2,color=BLUE,lw=3.2 if x[0]!=x[1] else 0,solid_capstyle="round")
    a.plot(np.mean(x),i-.12,"o",ms=5,color=BLUE,mec="white",mew=.7,label=T("道具の評価","Tool's score") if i==0 else None); a.plot(np.mean(y),i+.12,"D",ms=5,color=ORANGE,mec="white",mew=.7,label=T("新しい行での成績","Score on new rows") if i==0 else None)
a.set_yticks(range(4),[r[0] for r in rows]); a.set_ylim(3.6,-.6); a.set_xlim(.45,1.02); a.set_xlabel("F1"); a.grid(axis="x",color=GRID,lw=.5); a.set_axisbelow(True); a.tick_params(length=0); f.legend(loc="outside upper right",ncols=2,frameon=False,fontsize=7,handletextpad=.2,columnspacing=.8); save(f,"data-traps.pdf")
