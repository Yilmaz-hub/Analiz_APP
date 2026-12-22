import os,sys,pickle,logging,json,statistics as st; logging.disable(50); os.environ["OMP_NUM_THREADS"]="1"; sys.path.insert(0,"/home/user/Analiz_APP")
from multiprocessing import Pool
from decimal import Decimal as D
import pandas as pd, numpy as np
import strategy_candidates as sc, config, trade_execution as te
ORIG=te.compute_initial_stop
from technical_analysis import run_v1_strategy_backtest
from trade_execution import CostAssumptions
data,KN,NW=pickle.load(open("d.pkl","rb"))
b=data["BTC"]["Close"]; bok=b>b.rolling(200).mean()
C=[c for c in vars(config).values() if isinstance(c,type) and hasattr(c,"INITIAL_STOP_ATR_MULTIPLIER")]
T=pd.Timestamp
W={"gelistirme":(T("2018-01-01"),T("2022-06-30")),"dogrulama":(T("2022-07-01"),T("2026-12-21"))}
def one(a):
    s,w=a; f=data[s]; g=f.index.to_series().diff().dt.days; bad=g[g>5]
    if len(bad): f=f[f.index<bad.index[0]]
    if len(f)<260: return None
    x=f[(f.index>=max(W[w][0],f.index[200]))&(f.index<=W[w][1])]
    if len(x)<60: return None
    base=sc.candidate_decisions(f,{},sc.channel_candidate("KRIPTO"),None)
    k1={d:("BEKLE" if v=="AL" and not bool(bok.get(d,False)) else v) for d,v in base.items()}
    k2={d:("SAT" if not bool(bok.get(d,False)) else v) for d,v in base.items()}
    out={}
    for n,dec,m in (("K0",base,"2.5"),("K1",k1,"2.5"),("K2",k2,"2.5"),("K3",base,"4"),("K4",k1,"4")):
        te.compute_initial_stop=(lambda e,atr,m=m,o=ORIG: o(e, None if atr is None else D(atr)*D(m)/D("2.5")))
        r=run_v1_strategy_backtest(x,dec,initial_cash=D(1000000),trade_notional=D(1000),quantity_step=D("1e-12"),costs=CostAssumptions(D(0),D(5),D("0.1")))
        c=x["Close"]; eq=1.0; cv=pd.Series(np.nan,index=x.index); cv.iloc[0]=1.0; tr=[]
        for t in r["trades"]:
            e=float(t["entry"]); ret=float(t["pnl"])/(e*float(t["quantity"])); seg=c[(c.index>=t["entry_at"])&(c.index<t["exit_at"])]
            cv.loc[seg.index]=eq*seg/e; eq*=1+ret; cv.loc[t["exit_at"]]=eq; tr.append(ret)
        if r["position"]:
            seg=c[c.index>=r["position"]["entry_at"]]; cv.loc[seg.index]=eq*seg/float(r["position"]["entry"])
        out[n]=(cv.ffill(),tr)
    h=x["Close"]/float(x["Open"].iloc[1]); h.iloc[0]=1; out["TUT"]=(h,[])
    return s,w,out
def ann(c): return 100*(float(c.iloc[-1])**(365/max(1,(c.index[-1]-c.index[0]).days))-1)
def dd(c): return 100*float((c/c.cummax()-1).min())
if __name__=="__main__":
    with Pool(4) as p: R=[r for r in p.imap_unordered(one,[(s,w) for s in KN+NW if s in data for w in W],chunksize=2) if r]
    pickle.dump(R,open("r.pkl","wb"))
