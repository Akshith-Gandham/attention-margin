import hashlib
import json
import os

import yfinance as yf

DEV = "AAPL MSFT JPM XOM JNJ PG KO WMT PFE INTC CSCO ORCL IBM GE T VZ MRK PEP HD MCD".split()
TEST = "AMZN GOOGL V MA UNH CVX BAC WFC DIS NKE ABT TMO COST CMCSA ADBE TXN QCOM LOW MDT HON".split()
os.makedirs("data/prices", exist_ok=True)
man = {}
for t in DEV + TEST:
    df = yf.download(t, start="2009-06-01", end="2024-12-31", auto_adjust=True, progress=False, multi_level_index=False)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    p = f"data/prices/{t}.csv"
    df.to_csv(p)
    man[t] = {"rows": int(len(df)), "first": str(df.index[0].date()), "last": str(df.index[-1].date()),
              "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
    print(t, man[t]["rows"], man[t]["first"], man[t]["last"], flush=True)
json.dump({"dev": DEV, "test": TEST, "files": man, "yfinance": yf.__version__}, open("data/MANIFEST.json", "w"), indent=1)
