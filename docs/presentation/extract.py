"""Exporte les données des graphiques natifs du PowerPoint (aucune valeur inventée)."""
import json
from pathlib import Path

import pandas as pd

root = Path(r"C:\Users\USER\Downloads\projet4\transmobil-g04")
rep = json.loads((root / "artifacts/conformal/report_b.json").read_text(encoding="utf-8"))
out = {"report_keys": list(rep)}

# Segments : chercher la liste avec mondrian / cqr
def find_segments(obj):
    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "mondrian" in obj[0]:
        return obj
    if isinstance(obj, dict):
        for v in obj.values():
            r = find_segments(v)
            if r:
                return r
    if isinstance(obj, list):
        for v in obj:
            r = find_segments(v)
            if r:
                return r
    return None

out["segments"] = find_segments(rep)

def rolling_daily(path):
    f = pd.read_parquet(path)
    s = f.set_index("ts")["covered"].astype(float).sort_index().rolling("7D", min_periods=30).mean()
    s = s[s.index >= s.index.min() + pd.Timedelta("7D")]
    d = s.resample("1D").last().dropna()
    return {"dates": [x.strftime("%d/%m") for x in d.index], "values": [round(v, 4) for v in d.to_numpy()]}

out["aci"] = rolling_daily(root / "artifacts/conformal/aci_stream.parquet")
out["static"] = rolling_daily(root / "artifacts/conformal/static_stream.parquet")
Path(__file__).with_name("data.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(out["report_keys"])
print(json.dumps(out["segments"], ensure_ascii=False)[:1500])
print(len(out["aci"]["dates"]), min(out["aci"]["values"]), min(out["static"]["values"]))
