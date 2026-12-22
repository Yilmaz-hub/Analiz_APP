import sys,os,logging,pickle; logging.disable(50); sys.path.insert(0,"/home/user/Analiz_APP")
from concurrent.futures import ThreadPoolExecutor
import history
from data_fetchers import process_data
KNOWN="SOL XRP AVAX DOGE LINK ADA HBAR RENDER BNB LTC DOT ATOM NEAR TRX FET INJ SHIB ALGO VET".split()
NEW="UNI AAVE XLM ETC BCH EOS XTZ FIL SAND MANA AXS THETA ICP CRV COMP SNX ZEC DASH NEO IOTA QTUM ONT ZIL ENJ CHZ KAVA RUNE EGLD GRT 1INCH OP ARB APT SUI LUNA FTT WAVES XMR OMG SRM ANC BTT REEF UNFI".split()
def raw(b):
    try: return b,history.fetch_binance_daily(b+"-USD")
    except Exception as e: return b,None
with ThreadPoolExecutor(6) as ex: R=dict(ex.map(raw,["BTC"]+KNOWN+NEW))
if R["RENDER"] is not None:
    import pandas as pd; o=history.fetch_binance_daily("RNDR-USD")
    if o is not None: R["RENDER"]=pd.concat([o,R["RENDER"][R["RENDER"].index>o.index[-1]]])
D={}
for b,f in R.items():
    if f is None or len(f)<260: print("yok/kısa",b,None if f is None else len(f)); continue
    f=f[(f.index<="2026-12-21")]; f=f.drop(columns=[c for c in f if c not in("Open","High","Low","Close","Volume")])
    gap=f.index.to_series().diff().dt.days.max()
    D[b]=process_data(f,"x")[0]; 
    if gap>3 or f.index[-1]<pd.Timestamp("2026-12-20"): print(b,f.index[0].date(),f.index[-1].date(),"en uzun boşluk",gap)
pickle.dump((D,KNOWN,NEW),open("d.pkl","wb")); print(len(D))
