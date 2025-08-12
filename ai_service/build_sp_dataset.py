# build_sp_dataset.py
import os, re, glob, requests, pandas as pd, pymysql
from pdfminer.high_level import extract_text
from dotenv import load_dotenv
load_dotenv()

AI_API   = os.getenv("AI_API",   "http://127.0.0.1:8000")
DB_HOST  = os.getenv("DB_HOST",  "localhost")
DB_USER  = os.getenv("DB_USER",  "root")
DB_PASS  = os.getenv("DB_PASS",  "")
DB_NAME  = os.getenv("DB_NAME",  "isg_data")

THRESH_KIND    = float(os.getenv("THRESH_KIND", "0.70"))   # eğitim için biraz sıkı
THRESH_FACTOR  = float(os.getenv("THRESH_FACTOR", "0.70"))
THRESH_CURRENT = float(os.getenv("THRESH_CURRENT", "0.70"))

def read_text(fp):
    if fp.lower().endswith(".pdf"):
        return extract_text(fp)
    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def split_sentences(text):
    text = re.sub(r'\s+', ' ', text)
    return [s.strip() for s in re.split(r'(?<=[\.\!\?])\s+', text) if len(s.strip())>15]

def suggest(text):
    r = requests.post(f"{AI_API}/classify", json={"text": text}, timeout=60)
    r.raise_for_status()
    return r.json()

def db():
    return pymysql.connect(host=DB_HOST, user=DB_USER, password=DB_PASS,
                           database=DB_NAME, charset="utf8mb4",
                           cursorclass=pymysql.cursors.DictCursor)

def get_sp(kind, factor, current):
    con = db()
    try:
        with con.cursor() as c:
            c.execute("""
              SELECT c.severity, c.possibility
              FROM currents c
              JOIN factors f ON c.factor_id=f.id
              JOIN kinds   k ON f.kind_id=k.id
              WHERE k.name=%s AND f.name=%s AND c.name=%s
              LIMIT 1
            """, (kind, factor, current))
            row = c.fetchone()
            return (row["severity"], row["possibility"]) if row else (None, None)
    finally:
        con.close()

def main():
    files = glob.glob("docs/*.pdf") + glob.glob("docs/*.txt")
    rows = []
    for fp in files:
        try:
            txt = read_text(fp)
        except Exception as e:
            print("[WARN]", fp, e); continue
        sents = split_sentences(txt)
        for s in sents:
            try:
                resp = suggest(s)
                kc = resp.get("kind", {}).get("candidates", [])
                fc = resp.get("factor", {}).get("candidates", [])
                cc = resp.get("current", {}).get("candidates", [])
                if not (kc and fc and cc): 
                    continue
                k, f, c = kc[0], fc[0], cc[0]
                if k["score"]<THRESH_KIND or f["score"]<THRESH_FACTOR or c["score"]<THRESH_CURRENT:
                    continue

                sev, pos = get_sp(k["name"], f["name"], c["name"])
                if sev is None or pos is None:
                    continue

                rows.append({"text": s[:500], "severity": int(sev), "possibility": int(pos)})
            except Exception as e:
                print("[ERR]", os.path.basename(fp), e)

    df = pd.DataFrame(rows).drop_duplicates()
    out = "sp_train.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Üretildi: {out}  (satır: {len(df)})")

if __name__ == "__main__":
    main()
