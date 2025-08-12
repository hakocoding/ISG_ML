# approve_and_import.py — discover_candidates.csv'den onaylıları DB'ye ekler (insert-only)
import os, csv, argparse, requests
from dotenv import load_dotenv
load_dotenv()

NODE_API = os.getenv("NODE_API", "http://127.0.0.1:3000")

def main(as_manual=False):
    path = "discover_candidates.csv"
    if not os.path.exists(path):
        print("discover_candidates.csv bulunamadı.")
        return

    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        for row in r:
            if str(row.get("approve","")).strip() not in {"1","true","True","YES","yes"}:
                continue
            kind = row["kind"].strip()
            factor = row["factor"].strip()
            current = (row.get("current_final") or row.get("current_guess") or "").strip()
            if not (kind and factor and current): 
                continue
            rows.append({
                "kind": kind,
                "factor": factor,
                "current": current,
                "risk": row.get("risk_guess","")[:500],
                "suggestion": row.get("suggestion_guess","")[:500],
                "severity": int(row.get("severity_guess") or 3),
                "possibility": int(row.get("possibility_guess") or 3),
                "source_file": row.get("source_file") or None,
                "evidence": row.get("evidence") or None,
                "confidence": float(row.get("confidence") or 0.5),
                "created_by": "manual" if as_manual else "ai"
            })

    if not rows:
        print("Onaylı satır yok (approve=1).")
        return

    payload = {"rows": rows}
    url = f"{NODE_API}/api/bulk/currents?mode=insert_only"
    r = requests.post(url, json=payload, timeout=180)
    try:
        r.raise_for_status()
        print("DB bulk sonucu:", r.json())
    except Exception as e:
        print("Hata:", e, "Yanıt:", getattr(r, "text", ""))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-manual", action="store_true", help="Yeni kayıtları created_by='manual' olarak yaz")
    args = ap.parse_args()
    main(as_manual=args.as_manual)
