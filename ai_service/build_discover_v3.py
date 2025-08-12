# build_discover_v3.py — Yönetmeliklerden kural-tabanlı aday üretimi (lokal, eğitimsiz çekirdek + embedding destekli, anchor'lı kanıt seçimi)
import os, re, glob, csv
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from rapidfuzz import fuzz
import yaml

try:
    from pdfminer.high_level import extract_text
except Exception as e:
    raise RuntimeError("pdfminer.six gerekli. Kur: pip install pdfminer.six") from e

from sentence_transformers import SentenceTransformer, util

EMB_MODEL = os.getenv("EMB_MODEL", "intfloat/multilingual-e5-small")
DOCS_DIR  = os.getenv("DOCS_DIR", "docs")
OUT_DIR   = os.getenv("OUT_DIR", "out")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- yardımcılar ----------
def read_text(fp: str) -> str:
    if fp.lower().endswith(".pdf"):
        return extract_text(fp)
    return open(fp, "r", encoding="utf-8", errors="ignore").read()

def normalize_space(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()

def strip_nonrule_sections(text: str, excl: List[str]) -> str:
    blocks = re.split(r"\n{2,}", text)
    keep = []
    for b in blocks:
        head = normalize_space(b[:120]).upper()
        if any(k in head for k in excl):
            continue
        keep.append(b)
    return "\n\n".join(keep)

def split_sentences(text: str) -> List[str]:
    text = normalize_space(text.replace(" - ", " ").replace("- ", ""))
    sents = re.split(r'(?<=[\.\!\?:;])\s+', text)
    out = []
    for s in sents:
        s = s.strip()
        if len(s) < 20:
            continue
        digit_ratio = sum(ch.isdigit() for ch in s) / max(1, len(s))
        if digit_ratio > 0.25 and not re.search(r"\b(mm|cm|m|kg|kV|dB|l/dak|adet|%)\b", s.lower()):
            continue
        out.append(s)
    return out

def toks_from(text: str) -> List[str]:
    return [t for t in re.findall(r"[A-Za-zÇĞİÖŞÜçğişöü0-9]+", text.lower())]

# ---------- veri yapıları ----------
@dataclass
class FactorDef:
    id: str
    name: str
    synonyms: List[str]
    base_risk: Dict[str, int]
    durum_templates: List[Dict[str, str]]

# ---------- kuralları yükle ----------
def load_rules():
    tax = yaml.safe_load(open("rules/taxonomy.yaml", "r", encoding="utf-8"))
    pat = yaml.safe_load(open("rules/patterns.yaml", "r", encoding="utf-8"))

    factors = []
    for t in tax["types"]:
        for f in t["factors"]:
            factors.append(FactorDef(
                id=f["id"],
                name=f["name"],
                synonyms=f.get("synonyms", [f["name"]]),
                base_risk=f.get("base_risk", {"severity":3,"likelihood":3}),
                durum_templates=f.get("durum_templates", [])
            ))
    return factors, pat, tax

def build_factor_index(model, factors: List[FactorDef]):
    names = []
    for f in factors:
        names += [f.name] + f.synonyms
    embs = model.encode(["passage: "+n for n in names], normalize_embeddings=True, convert_to_numpy=True)
    idx = {}
    k = 0
    for f in factors:
        n = 1 + len(f.synonyms)
        idx[f.id] = list(range(k, k+n))
        k += n
    return embs, idx

# ---------- puanlayıcılar ----------
def normative_score(s: str, pat: Dict[str, Any]) -> float:
    low = s.lower()
    score = 0.0
    for w in pat["normative"]["obligation"]:
        if w in low: score += 1.0
    for w in pat["normative"]["prohibition"]:
        if w in low: score += 1.2
    for w in pat["normative"]["periodicity"]:
        if w in low: score += 0.6
    return score

def factor_match(s: str, model, emb_mat, idx_map, factors: List[FactorDef]) -> Tuple[str, float]:
    best_id, best_sc = None, 0.0
    q = model.encode("query: "+s, normalize_embeddings=True)
    for f in factors:
        fuzzy = max([fuzz.token_set_ratio(s, syn) for syn in ([f.name]+f.synonyms)]) / 100.0
        eidx = idx_map[f.id]
        sim = float(util.cos_sim(q, emb_mat[eidx]).max())
        sc = 0.7*fuzzy + 0.3*sim
        if sc > best_sc:
            best_sc, best_id = sc, f.id
    return best_id, best_sc

def propose_durum(s: str, factor: FactorDef, pat: Dict[str, Any]) -> List[Dict[str,str]]:
    low = s.lower()
    proposals = []
    for rule in pat["durum_rules"]:
        if any(k in low for k in rule["if_any_of"]):
            for d in rule["propose"]:
                tmpl = next((t for t in factor.durum_templates if t["id"]==d), None)
                if tmpl:
                    proposals.append({"durum_id": d, "title": tmpl["title"], "suggest": tmpl["suggest"]})
    return proposals

def risk_from_text(base: Dict[str,int], s: str, pat: Dict[str, Any]) -> Tuple[int,int]:
    sev, lik = base["severity"], base["likelihood"]
    low = s.lower()
    if any(k in low for k in pat["risk_keywords"]["deadly"]):
        sev = min(5, sev+1)
    if any(k in low for k in pat["normative"]["periodicity"]):
        lik = min(5, lik+1)
    return sev, lik

# ---------- kanıt (evidence) seçiminde anchor şartı ----------
def make_anchors(fdef: FactorDef) -> List[str]:
    # faktör adı + sinonimlerden kelime seti
    toks = set()
    for term in [fdef.name] + fdef.synonyms:
        toks.update(toks_from(term))
    # tek harfli çok kısa taneleri at
    return [t for t in toks if len(t) >= 3]

def select_evidence(sentences: List[str], sent_vecs, center_idx: int, anchors: List[str], model, qtext: str) -> str:
    def has_anchor(s: str) -> bool:
        low = s.lower()
        return any(a in low for a in anchors)

    q = model.encode("query: "+qtext, normalize_embeddings=True)
    best_j, best_sc = None, -1e9

    # yakın çevrede anchor'lı en iyi cümleyi seç
    for j in range(center_idx-3, center_idx+4):
        if not (0 <= j < len(sentences)): 
            continue
        s = sentences[j]
        if not has_anchor(s): 
            continue
        sim = float(util.cos_sim(q, sent_vecs[j]))
        sc = sim - 0.02*abs(j-center_idx)
        if sc > best_sc:
            best_sc, best_j = sc, j

    if best_j is not None:
        return sentences[best_j]

    # fallback 1: tüm belgede anchor içeren ilk cümle
    for j, s in enumerate(sentences):
        if has_anchor(s):
            return s

    # fallback 2: merkez cümle
    return sentences[center_idx]

# ---------- aday faktör çıkarımı (daha temiz noun-head filtresiyle) ----------
def candidate_factor_from_context(s: str, pat: Dict[str, Any]) -> str:
    m = re.search(
        r"([A-Za-zÇĞİÖŞÜçğişöü0-9\-\s]{8,80})\s+(olmalıdır|bulundurulmalıdır|bulundurulur|yasaktır|yerleştirilir|tesis edilir|konulur|sağlanır|uygulanır)",
        s, flags=re.IGNORECASE)
    if not m:
        return ""
    chunk = normalize_space(m.group(1))
    stop = set(pat.get("candidate_stopwords", []))
    toks = [t for t in re.split(r"[^\wçğıöşüÇĞİÖŞÜ\-]+", chunk) if t]
    toks = [t for t in toks if t.lower() not in stop]
    if len(toks) < 2:
        return ""
    # baş isim kontrolü: son kelime, bilinen ekipman/tesis başlıklarından biri olmalı
    head = toks[-1].lower()
    heads = set([h.lower() for h in pat.get("candidate_heads", [])])
    if head not in heads:
        return ""
    return " ".join(toks[-3:])

# ---------- ana akış ----------
def main():
    factors, pat, tax = load_rules()
    model = SentenceTransformer(EMB_MODEL)

    emb_mat, idx_map = build_factor_index(model, factors)
    files = sorted(glob.glob(os.path.join(DOCS_DIR, "*.pdf")) + glob.glob(os.path.join(DOCS_DIR, "*.txt")))

    rows, new_factor_candidates = [], []
    # duplicate önleme: (type,factor,durum_id) -> best row
    best_by_key: Dict[Tuple[str,str,str], Dict[str,Any]] = {}

    for fp in files:
        try:
            raw = read_text(fp)
        except Exception as e:
            print("[WARN]", fp, e)
            continue

        txt = strip_nonrule_sections(raw, pat["normative"]["exclude_sections"])
        sents = split_sentences(txt)
        if not sents:
            continue
        # belge sentence embedding'leri (kanıt seçiminde kullanıyoruz)
        sent_vecs = model.encode(["passage: "+s for s in sents], normalize_embeddings=True, convert_to_numpy=True)

        for i, s in enumerate(sents):
            nsc = normative_score(s, pat)
            if nsc < 1.0:
                continue

            fid, fsc = factor_match(s, model, emb_mat, idx_map, factors)
            if not fid or fsc < 0.55:
                # yeni faktör adayı denemesi
                cand = candidate_factor_from_context(s, pat)
                if cand:
                    new_factor_candidates.append({
                        "candidate_factor": cand,
                        "evidence": s[:400],
                        "source_file": os.path.basename(fp),
                        "confidence": round(min(0.9, 0.45 + 0.25*nsc), 3),
                        "needs_mapping": True
                    })
                continue

            fdef = next(f for f in factors if f.id == fid)
            durums = propose_durum(s, fdef, pat)
            if not durums:
                continue

            # ANCHORLI KANIT SEÇİMİ
            anchors = make_anchors(fdef)
            qtext = f"{fdef.name} {durums[0]['title']} zorunlu uygun standart alarm ikaz levha ölçüm kontrol bakım periyodik numune analiz"
            evidence = select_evidence(sents, sent_vecs, i, anchors, model, qtext)

            sev, lik = risk_from_text(fdef.base_risk, s, pat)
            conf = round(min(0.99, 0.5*nsc + 0.5*fsc), 3)

            ftype = next(t["name"] for t in tax["types"] if any(ff["id"]==fid for ff in t["factors"]))

            for d in durums:
                row = {
                    "type": ftype,
                    "factor": fdef.name,
                    "durum_id": d["durum_id"],
                    "durum": d["title"],
                    "risk_likelihood": lik,
                    "risk_severity": sev,
                    "suggestion": d["suggest"],
                    "evidence_snippet": evidence[:400],
                    "source_file": os.path.basename(fp),
                    "source_files": os.path.basename(fp),
                    "confidence": conf
                }
                key = (row["type"], row["factor"], row["durum_id"])
                if key not in best_by_key or row["confidence"] > best_by_key[key]["confidence"]:
                    best_by_key[key] = row

    rows = list(best_by_key.values())

    # çıktı
    out_csv = os.path.join(OUT_DIR, "discover.csv")
    cols = ["type","factor","durum_id","durum","risk_likelihood","risk_severity",
            "suggestion","evidence_snippet","source_file","source_files","confidence"]
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow(r)

    cand_csv = os.path.join(OUT_DIR, "new_factor_candidates.csv")
    if new_factor_candidates:
        ccols = ["candidate_factor","evidence","source_file","confidence","needs_mapping"]
        with open(cand_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ccols); w.writeheader()
            for r in new_factor_candidates: w.writerow(r)

    print(f"✓ Adaylar: {out_csv} ({len(rows)} kayıt)")
    if new_factor_candidates:
        print(f"✓ Yeni faktör adayları: {cand_csv} ({len(new_factor_candidates)} kayıt)")

if __name__ == "__main__":
    main()
