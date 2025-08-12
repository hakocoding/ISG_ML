# build_from_docs_auto.py — v3: embedding tabanlı risk/öneri seçimi, insert-only
import os, re, glob, requests, pandas as pd
from pdfminer.high_level import extract_text
from sentence_transformers import SentenceTransformer, util
from dotenv import load_dotenv
load_dotenv()

AI_API   = os.getenv("AI_API",   "http://127.0.0.1:8000")
NODE_API = os.getenv("NODE_API", "http://127.0.0.1:3000")
MODEL_NAME = os.getenv("MODEL_NAME", "intfloat/multilingual-e5-small")

THRESH_KIND    = float(os.getenv("THRESH_KIND", "0.75"))
THRESH_FACTOR  = float(os.getenv("THRESH_FACTOR", "0.75"))
THRESH_CURRENT = float(os.getenv("THRESH_CURRENT", "0.75"))

def read_text(fp):
    if fp.lower().endswith(".pdf"):
        return extract_text(fp)
    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def split_sentences(text):
    text = re.sub(r'\s+', ' ', text)
    # tireli kesilmeleri düzelt
    text = text.replace(" - ", " ").replace("- ", "")
    raw = re.split(r'(?<=[\.\!\?:;])\s+', text)
    out = []
    for s in raw:
        s = s.strip()
        if len(s) < 12: continue
        # sayı/tablo filtresi
        digit_ratio = sum(ch.isdigit() for ch in s) / max(1, len(s))
        if digit_ratio > 0.25:  # çok sayılı satırlar
            continue
        if s.lower().startswith(("ek-", "ek ")):
            continue
        out.append(s)
    return out

def classify(text):
    r = requests.post(f"{AI_API}/classify", json={"text": text}, timeout=60)
    r.raise_for_status()
    return r.json()

def bulk_post(rows):
    payload = {"rows": rows}
    r = requests.post(f"{NODE_API}/api/bulk/currents?mode=insert_only",
                      json=payload, timeout=180)
    r.raise_for_status()
    return r.json()

def pick_by_embedding(sentences, sent_vecs, center_idx, qtext, bonus_keywords=None):
    # Önce pencere (i-3..i+3), sonra tüm belge
    idxs = list(range(max(0, center_idx-3), min(len(sentences), center_idx+4)))
    if not idxs: idxs = list(range(len(sentences)))
    best = None; best_score = -1e9

    def score_for(j):
        v = sent_vecs[j]
        sim = float(util.cos_sim(qvec, v))  # [-1,1]
        # yakınlığa küçük bir bonus
        prox = -abs(j-center_idx)*0.02
        bonus = 0.0
        if bonus_keywords:
            t = sentences[j].lower()
            if any(k in t for k in bonus_keywords):
                bonus += 0.1
        return sim + prox + bonus

    # sorgu embedding
    qvec = model.encode("query: "+qtext, convert_to_numpy=True, normalize_embeddings=True)

    # pencere
    for j in idxs:
        s = score_for(j)
        if s > best_score and 8 < len(sentences[j].split()) < 60:
            best_score, best = s, sentences[j]

    # pencere yeterli değilse tüm belge
    if best is None:
        for j in range(len(sentences)):
            s = score_for(j)
            if s > best_score and 8 < len(sentences[j].split()) < 60:
                best_score, best = s, sentences[j]

    return best or sentences[center_idx]

model = SentenceTransformer(MODEL_NAME)

def main(write_to_db=True):
    files = glob.glob("docs/*.pdf") + glob.glob("docs/*.txt")
    out_map = {}

    for fp in files:
        try:
            txt = read_text(fp)
        except Exception as e:
            print("[WARN]", fp, e); continue
        sents = split_sentences(txt)
        if not sents: continue

        # tüm cümleler için embedding (tek sefer)
        sent_vecs = model.encode(["passage: "+s for s in sents],
                                 convert_to_numpy=True, normalize_embeddings=True)

        for i, s in enumerate(sents):
            try:
                resp = classify(s)
                kc = resp.get("kind", {}).get("candidates", [])
                fc = resp.get("factor", {}).get("candidates", [])
                cc = resp.get("current", {}).get("candidates", [])
                if not (kc and fc and cc): 
                    continue
                k, f, c = kc[0], fc[0], cc[0]
                if k["score"]<THRESH_KIND or f["score"]<THRESH_FACTOR or c["score"]<THRESH_CURRENT:
                    continue

                sev = int(resp.get("severity_pred", 0) or 3)
                pos = int(resp.get("possibility_pred", 0) or 3)

                # Embedding tabanlı sorgular (elle liste yok)
                q_sug = f"{k['name']} {f['name']} {c['name']} öneri yapılmalıdır gereklidir yasaktır talimat"
                q_risk= f"{k['name']} {f['name']} {c['name']} risk tehlike yaralanma yangın kaza"

                suggestion = pick_by_embedding(sents, sent_vecs, i, q_sug)
                risk       = pick_by_embedding(sents, sent_vecs, i, q_risk)

                key = (k["name"], f["name"], c["name"])
                conf = float(k["score"])*float(f["score"])*float(c["score"])

                row = {
                    "kind": key[0], "factor": key[1], "current": key[2],
                    "risk": risk[:500], "suggestion": suggestion[:500],
                    "severity": 1 if sev<1 else 5 if sev>5 else sev,
                    "possibility": 1 if pos<1 else 5 if pos>5 else pos,
                    "source_file": os.path.basename(fp),
                    "evidence": s[:500],
                    "confidence": round(conf, 4),
                }
                if key not in out_map or conf > out_map[key]["_conf"]:
                    out_map[key] = {**row, "_conf": conf}
            except Exception as e:
                print("[ERR]", os.path.basename(fp), e)

    rows = [{k:v for k,v in r.items() if k!="_conf"} for r in out_map.values()]
    df = pd.DataFrame(rows).sort_values(["kind","factor","current"])
    df.to_csv("rows_from_docs_auto.csv", index=False, encoding="utf-8-sig")
    print(f"Üretildi: rows_from_docs_auto.csv (satır: {len(df)})")

    if write_to_db and rows:
        res = bulk_post(rows)
        print("DB bulk sonucu:", res)
        try:
            requests.post(f"{AI_API}/refresh", timeout=30)
            print("AI index refresh: OK")
        except Exception as e:
            print("AI refresh hata:", e)

if __name__ == "__main__":
    main(write_to_db=True)
