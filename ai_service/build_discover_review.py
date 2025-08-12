# build_discover_review.py — Keşif (review): yeni current adaylarını çıkar (DB'ye yazmaz)
import os, re, glob, csv, time, json
import requests
import numpy as np
from pdfminer.high_level import extract_text
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

AI_API     = os.getenv("AI_API", "http://127.0.0.1:8000")
MODEL_NAME = os.getenv("MODEL_NAME", "intfloat/multilingual-e5-small")

# Keşif eşiği ve kurallar (gerekirse .env ile override edebilirsin)
DISC_KIND_MIN    = float(os.getenv("DISC_KIND_MIN", "0.70"))
DISC_FACTOR_MIN  = float(os.getenv("DISC_FACTOR_MIN", "0.55"))
DISC_CURR_MAX    = float(os.getenv("DISC_CURR_MAX", "0.80"))   # top current bundan düşükse aday
DISC_MARGIN_MAX  = float(os.getenv("DISC_MARGIN_MAX", "0.06")) # top1 - top2 < margin ise aday

# Metin / sezgisel token setleri
NEG_TOKENS = [
    "yok","değil","eksik","uygunsuz","geçmiş","gecikmiş","kapalı","yetersiz",
    "bulunmuyor","çalışmıyor","yasak","tehlikeli","riskli","olmamalı","olmaz","izin verilmez"
]
POS_CURRENT = {"Tamamen uygun","Güncel eğitim almış"}

# Birim yakalama regex'i (sayı + birim)
UNIT_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s?(cm|mm|m|kg|g|ton|°c|c|dk|s|saniye|dakika|saat|gün|hafta|ay|yıl|periyot)\b",
    flags=re.IGNORECASE
)

# Cümle uzunluğu alt/üst sınırı (kelime)
MIN_WORDS = int(os.getenv("MIN_WORDS", "9"))
MAX_WORDS = int(os.getenv("MAX_WORDS", "70"))

# Ağ yeniden deneme ayarları
REQ_TIMEOUT  = int(os.getenv("REQ_TIMEOUT", "60"))
REQ_RETRIES  = int(os.getenv("REQ_RETRIES", "3"))
REQ_BACKOFF  = float(os.getenv("REQ_BACKOFF", "1.5"))

# ----------------- Yardımcılar -----------------

def read_text(fp: str) -> str:
    """PDF/TXT oku, satır sonlarını düzelt, tireli kaynaşmaları toparla."""
    if fp.lower().endswith(".pdf"):
        raw = extract_text(fp)
    else:
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()

    if not raw:
        return ""

    # PDF kaynaklı kırıklar
    txt = raw.replace("\u00ad", "")                     # soft hyphen
    txt = re.sub(r"-\s*\n", "", txt)                    # satır sonu tire birleşimi
    txt = re.sub(r"\n{2,}", "\n", txt)                  # fazla boş satır
    txt = re.sub(r"(?<!\n)\n(?!\n)", " ", txt)          # tek \n -> boşluk
    txt = re.sub(r"\s+", " ", txt)                      # çoklu boşluk
    return txt.strip()

_ABBR_RE = re.compile(
    r"\b(Dr|Sn|No|Mad|Md|Bkz|bkz|Örn|örn|vb|vs|Say|Sf|sf|s)\.",
    flags=re.UNICODE
)

def split_sentences(text: str):
    """Basit ama sağlam cümleleyici (kısaltmaları korur, tablo/başlık gürültüsünü kırpar)."""
    if not text:
        return []

    # Kısaltma noktalarını geçici işaretle
    marked = _ABBR_RE.sub(lambda m: m.group(0)[:-1] + "§", text)

    # Nokta/ünlem/soru/iki nokta/; sonrası böl
    raw = re.split(r"(?<=[\.\!\?:;])\s+", marked)

    out = []
    for s in raw:
        s = s.replace("§", ".").strip()
        if len(s) < 12:
            continue

        # Aşırı rakam satırını ele (birim varsa tut)
        digit_ratio = sum(ch.isdigit() for ch in s) / max(1, len(s))
        has_unit = bool(UNIT_RE.search(s))
        if digit_ratio > 0.25 and not has_unit:
            continue

        # Çok kısa başlık/numara/ek satırı ele
        if s.lower().startswith(("ek-", "ek ")):
            continue
        alpha = sum(ch.isalpha() for ch in s)
        if alpha and s.upper() == s and len(s.split()) <= 6:
            continue

        # Kelime sınırı
        n_words = len(s.split())
        if not (MIN_WORDS <= n_words <= MAX_WORDS):
            continue

        out.append(s)
    return out

def _req_post_json(session: requests.Session, url: str, payload: dict):
    """Sağlam POST -> JSON (retry/backoff)."""
    last_err = None
    for attempt in range(1, REQ_RETRIES + 1):
        try:
            r = session.post(url, json=payload, timeout=REQ_TIMEOUT)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
            if attempt < REQ_RETRIES:
                time.sleep(REQ_BACKOFF ** attempt)
            else:
                raise last_err

def classify(session: requests.Session, text: str) -> dict:
    return _req_post_json(session, f"{AI_API}/classify", {"text": text})

def embed_all(model: SentenceTransformer, sents):
    """E5 ailesi için 'passage:' öneki ile normalize edilmiş vektörler."""
    return model.encode(
        ["passage: " + s for s in sents],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

def _cos_sim_1d(u: np.ndarray, v: np.ndarray) -> float:
    # encode'de normalize_embeddings=True olduğu için dot = cosine
    return float(np.dot(u, v))

def pick_by_embedding(model, sentences, sent_vecs, center_idx, qtext):
    """Sorguya en yakın cümleyi seç (yakınlık + yerel bağlam cezası)."""
    q = model.encode("query: " + qtext, convert_to_numpy=True, normalize_embeddings=True)
    best, best_score = None, -1e9

    def score(j: int) -> float:
        if not (0 <= j < len(sentences)):
            return -1e9
        s = sentences[j]
        wc = len(s.split())
        if not (MIN_WORDS <= wc <= MAX_WORDS):
            return -1e9
        sim = _cos_sim_1d(q, sent_vecs[j])
        prox = -abs(j - center_idx) * 0.03  # bağlamsal yakınlığa küçük bir ağırlık
        return sim + prox

    # Önce yerel pencere
    for j in range(center_idx - 3, center_idx + 4):
        sc = score(j)
        if sc > best_score:
            best_score, best = sc, (sentences[j] if 0 <= j < len(sentences) else best)

    # Yetersizse tüm belge
    if best is None:
        for j in range(len(sentences)):
            sc = score(j)
            if sc > best_score:
                best_score, best = sc, sentences[j]
    return best

def make_title(sentence: str) -> str:
    s = re.sub(r'[\(\)\[\]\{\}"“”]', ' ', sentence)
    s = re.sub(r'\s+', ' ', s).strip()
    toks = s.split()
    lower = [t.lower() for t in toks]

    # negatif/uyarı çekirdekleri etrafında pencere
    keys = set(NEG_TOKENS) | {"yasaktır","gerekir","gereklidir","zorunlu","talimat","kural","uyarı"}
    idx = next((i for i, t in enumerate(lower) if any(k in t for k in keys)), 0)

    start = max(0, idx - 3)
    end = min(len(toks), idx + 6)
    window = toks[start:end] if end - start >= 4 else toks[:8]

    stp = {"ve","ile","için","da","de","bir","bu","şu","olan","gibi","veya","vb.","ancak","fakat","ileti","uyarın"}
    window = [w for w in window if w.lower() not in stp]
    title = " ".join(window[:8]).strip(" .,:;")
    return title[:1].upper() + title[1:]

# ----------------- Ana akış -----------------

model = SentenceTransformer(MODEL_NAME)

def main():
    session = requests.Session()

    files = glob.glob("docs/*.pdf") + glob.glob("docs/*.txt")
    files.sort()

    out = {}
    total_scanned = 0

    for fp in files:
        base = os.path.basename(fp)
        try:
            txt = read_text(fp)
        except Exception as e:
            print("[WARN] Okuma hatası:", base, e)
            continue

        sents = split_sentences(txt)
        if not sents:
            continue

        vecs = embed_all(model, sents)

        for i, s in enumerate(sents):
            total_scanned += 1
            try:
                resp = classify(session, s)  # { kind: {candidates: [...]}, ... }

                kc = (resp.get("kind") or {}).get("candidates") or []
                fc = (resp.get("factor") or {}).get("candidates") or []
                cc = (resp.get("current") or {}).get("candidates") or []

                if not kc or not fc:
                    continue

                k, f = kc[0], fc[0]
                k_score = float(k.get("score", 0.0))
                f_score = float(f.get("score", 0.0))
                if k_score < DISC_KIND_MIN or f_score < DISC_FACTOR_MIN:
                    continue

                c1 = cc[0] if len(cc) >= 1 else None
                c2 = cc[1] if len(cc) >= 2 else None
                c1_score = float(c1.get("score", 0.0)) if c1 else 0.0
                c2_score = float(c2.get("score", 0.0)) if c2 else 0.0

                # Adaylık koşulları
                curr_low_conf = (c1 is None) or (c1_score < DISC_CURR_MAX)
                margin = c1_score - c2_score
                margin_ambig = (c1 and c2 and (margin < DISC_MARGIN_MAX))

                t = s.lower()
                neg_in_sent = any(n in t for n in NEG_TOKENS)
                pos_curr = bool(c1 and (c1.get("name") in POS_CURRENT))
                mismatch = bool(neg_in_sent and pos_curr)

                if not (curr_low_conf or margin_ambig or mismatch):
                    continue

                current_guess = make_title(s)

                # Belgeden destekleyici öneri/risk cümleleri
                q_sug = f"{k['name']} {f['name']} {current_guess} öneri gereklidir uyulmalıdır talimat kural"
                q_risk = f"{k['name']} {f['name']} {current_guess} risk tehlike yaralanma yangın kaza"
                suggestion = pick_by_embedding(model, sents, vecs, i, q_sug) or s
                risk       = pick_by_embedding(model, sents, vecs, i, q_risk) or s

                # Skor stringleri
                k_s  = f"{k_score:.2f}"
                f_s  = f"{f_score:.2f}"
                c1_s = f"{c1_score:.2f}"
                c2_s = f"{c2_score:.2f}"

                # "Adaylık güveni": k ve f yüksek, current düşük/ambig ise yüksek
                # Not: önceki sürüm current yüksekken ürünü artırıyordu; burada tersine çeviriyoruz.
                # Ayrıca küçük marj (belirsizlik) bonus puan sağlar.
                ambiguity_bonus = max(0.0, (DISC_MARGIN_MAX - margin)) if (c1 and c2) else 0.0
                candidate_conf = k_score * f_score * (1.0 - c1_score) * (1.0 + ambiguity_bonus)

                key = (k['name'], f['name'], current_guess, base)  # dosya bazında ayır

                row = {
                    "approve": 0,
                    "kind": k["name"],
                    "factor": f["name"],
                    "current_guess": current_guess,
                    "current_final": "",
                    "severity_guess": int(resp.get("severity_pred", 0) or 3),
                    "possibility_guess": int(resp.get("possibility_pred", 0) or 3),
                    "suggestion_guess": (suggestion or "")[:500],
                    "risk_guess": (risk or "")[:500],
                    "evidence": s[:500],
                    "source_file": base,
                    "confidence": round(candidate_conf, 4),
                    "_scores": f"k:{k_s} f:{f_s} c1:{c1_s} c2:{c2_s}"
                }

                # Aynı key'e dair en güvenilir adayı tut
                prev = out.get(key)
                if (prev is None) or (row["confidence"] > prev["confidence"]):
                    out[key] = row

            except Exception as e:
                # Sadece bu cümleyi atla, akışı öldürme
                print(f"[ERR] {base} @sent#{i}: {e}")

    path = "discover_candidates.csv"
    cols = [
        "approve","kind","factor","current_guess","current_final",
        "severity_guess","possibility_guess","suggestion_guess","risk_guess",
        "evidence","source_file","confidence","_scores"
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(out.values(), key=lambda x: (-x["confidence"], x["kind"], x["factor"])):
            w.writerow({c: r.get(c, "") for c in cols})

    print(f"Oluşturuldu: {path} (aday sayısı: {len(out)} / taranan cümle: {total_scanned})")
    print("CSV'de approve=1 yapıp current_final'i gerekiyorsa düzeltin; sonra approve_and_import.py ile içe aktarın (insert-only).")

if __name__ == "__main__":
    main()
