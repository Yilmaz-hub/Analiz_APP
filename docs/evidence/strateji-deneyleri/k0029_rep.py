import pickle,statistics as st,pandas as pd
from k0029_sim import KN,NW,ann,dd
R=pickle.load(open("r.pkl","rb"))
for name,S in (("BİLİNEN",KN),("HİÇ BAKILMAMIŞ",NW)):
    for w in ("gelistirme","dogrulama"):
        X=[(s,o) for s,ww,o in R if ww==w and s in S]; print(f"== {name} {w} coin={len(X)}")
        for k in ("K0","K1","K2","K3","K4","TUT"):
            P=pd.concat([o[k][0].pct_change() for _,o in X],axis=1).mean(axis=1).fillna(0); c=(1+P).cumprod()
            A=[ann(o[k][0]) for _,o in X]; t=[v for _,o in X for v in o[k][1]]; l=-sum(v for v in t if v<0)
            print(f"{k:4} sepet yıllık {ann(c):6.1f} düşüş {dd(c):6.1f} oran {ann(c)/-dd(c):5.2f} | medyan yıllık {st.median(A):6.1f} medyan düşüş {st.median(dd(o[k][0]) for _,o in X):6.1f} | işlem {len(t):4} kazanan% {100*sum(v>0 for v in t)/max(1,len(t)):.0f} ort% {100*st.mean(t) if t else 0:.1f} PF {sum(v for v in t if v>0)/l if l else 0:.2f}")
