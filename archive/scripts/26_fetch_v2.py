import datetime as dt
import hashlib
import json
import os

import yfinance as yf

OLD_DEV = "AAPL MSFT JPM XOM JNJ PG KO WMT PFE INTC CSCO ORCL IBM GE T VZ MRK PEP HD MCD".split()
OLD_TEST = "AMZN GOOGL V MA UNH CVX BAC WFC DIS NKE ABT TMO COST CMCSA ADBE TXN QCOM LOW MDT HON".split()
NEW = "AMGN BA BMY CAT DE GILD GS LMT MMM MO NEE NVDA SBUX TGT UNP UPS USB MS AXP CVS".split()
today = dt.date.today()
os.makedirs("data/prices_v2", exist_ok=True)
man = {}
for t in OLD_DEV + OLD_TEST + NEW:
    df = yf.download(t, start="2009-06-01", end=str(today), auto_adjust=True, progress=False, multi_level_index=False)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df = df[df.index.date < today]
    p = f"data/prices_v2/{t}.csv"
    df.to_csv(p)
    n_pre = int((df.index < "2019-01-01").sum())
    man[t] = {"rows": int(len(df)), "rows_before_2019": n_pre, "first": str(df.index[0].date()), "last": str(df.index[-1].date()),
              "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
    print(t, man[t]["rows"], man[t]["first"], man[t]["last"], flush=True)
json.dump({"dev": OLD_DEV, "old_test": OLD_TEST, "new": NEW, "fetched": str(today), "files": man, "yfinance": yf.__version__},
          open("data/MANIFEST_v2.json", "w"), indent=1)
