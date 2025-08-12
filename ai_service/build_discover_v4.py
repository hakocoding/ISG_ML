# build_discover_v4.py — Tam otomatik keşif + (eşik üstü) yeni faktörleri taxonomy.yaml'a terfi
import os, re, glob, csv, unicodedata, yaml
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from collections import defaultdict

from pdfminer.high_level import extract_text
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer, util

# ---------------- CFG / ENV ----------------
EMB_MODEL = os.getenv("EMB_MODEL", "intfloat/multilingual-e5-small")
DOCS_DIR  = os.getenv("DOCS_DIR", "docs")
OUT_DIR   = os.getenv("OUT_DIR", "out")
AUTO_PROMOTE = os.getenv("AUTO_PROMOTE", "1").lower() in ("1","true","yes")
PROMOTE_CONFIRM = os.getenv("PROMOTE_CONFIRM", "0").lower() in ("1","true","yes")

RULES_TAX = "rules/taxonomy.yaml"
RULES_PAT = "rules/patterns.yaml"
AUDIT_LOG = os.path.join(OUT_DIR, "taxonomy_audit.log")

os.makedirs(OUT_DIR, exist_ok=True)

# -------------- Utils ----------------------
def read_text(fp: str) -> str:
    if fp.lower().endswith(".pdf"):
        try:
            return extract_text(fp)
        except Exception:
            return ""
    return open(fp, "r", encoding="utf-8", errors="ignore").read()

def normalize_space(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()

def strip_nonrule_sections(text: str, excl: List[str]) -> str:
    # başlıklara göre kaba kırpma
    blocks = re.split(r"\n{2,}", text)
    keep = []
    for b in blocks:
        head = normalize_space(b[:120]).upper()
        if any(k in head for k in excl):
            continue
        keep.append(b)
    return "\n\n".join(keep)

def split_sentences(text: str, units: List[str]) -> List[str]:
    text = normalize_space(text.replace(" - ", " ").replace("- ", ""))
    sents = re.split(r'(?<=[\.\!\?:;])\s+', text)
    out = []
    for s in sents:
        s = s.strip()
        if len(s) < 25:
            continue
        digit_ratio = sum(ch.isdigit() for ch in s) / max(1, len(s))
        has_unit = any(re.search(rf"\b{re.escape(u)}\b", s.lower()) for u in units)
        if digit_ratio > 0.25 and not has_unit:
            continue
        out.append(s)
    return out

def slugify(s: str) -> str:
    s = s.lower()
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode('ascii')
    s = re.sub(r'[^a-z0-9]+', '_', s).strip('_')
    return s[:48] or "faktor"

# -------------- Data classes ---------------
@dataclass
class FactorDef:
    id: str
    name: str
    synonyms: List[str]
    base_risk: Dict[str, int]
    durum_templates: List[Dict[str, str]]
    must_terms: List[str]

# -------------- Load rules -----------------
def load_rules():
    tax = yaml.safe_load(open(RULES_TAX, "r", encoding="utf-8"))
    pat = yaml.safe_load(open(RULES_PAT, "r", encoding="utf-8"))

    factors = []
    for t in tax.get("types", []):
        for f in t.get("factors", []):
            factors.append(FactorDef(
                id=f["id"],
                name=f["name"],
                synonyms=f.get("synonyms", [f["name"]]),
                base_risk=f.get("base_risk", {"severity":3, "likelihood":3}),
                durum_templates=f.get("durum_templates", []),
                must_terms=f.get("must_terms", [])
            ))
    return factors, pat, tax

def build_factor_index(model, factors: List[FactorDef]):
    names = []
    for f in factors:
        names += [f.name] + f.synonyms
    if names:
        embs = model.encode(["passage: "+n for n in names], normalize_embeddings=True)
    else:
        import numpy as np
        embs = np.zeros((1, 384), dtype="float32")
    idx = {}
    k = 0
    for f in factors:
        n = 1 + len(f.synonyms)
        idx[f.id] = list(range(k, k+n))
        k += n
    return embs, idx

# ---- domain_entities'i taksonomiden genişlet ----
def expand_domain_entities_from_tax(pat: Dict[str, Any], factors: List[FactorDef]):
    ents = set(e.strip().lower() for e in pat.get("domain_entities", []))
    for f in factors:
        for nm in [f.name] + f.synonyms:
            nm = nm.strip().lower()
            if nm:
                ents.add(nm)
    pat["domain_entities"] = sorted(ents)

# -------------- Scoring / matching ----------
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

def _hard_guard_terms(f: FactorDef, sent_low: str) -> bool:
    # en az iki must_term varsa, cümlede en az iki tanesi ayrı ayrı geçmeli
    if f.must_terms and len(f.must_terms) >= 2:
        hits = sum(1 for t in f.must_terms if re.search(rf"\b{re.escape(t.lower())}\b", sent_low))
        return hits >= 2
    return True

def factor_match(s: str, model, emb_mat, idx_map, factors: List[FactorDef], min_thr=0.55) -> Tuple[str, float]:
    if not factors:
        return None, 0.0
    best_id, best_sc = None, 0.0
    q = model.encode("query: "+s, normalize_embeddings=True)
    for f in factors:
        fuzzy = max([fuzz.token_set_ratio(s, syn) for syn in ([f.name]+f.synonyms)]) / 100.0
        eidx = idx_map[f.id]
        sim = float(util.cos_sim(q, emb_mat[eidx]).max())
        sc = 0.7*fuzzy + 0.3*sim
        if sc > best_sc:
            best_sc, best_id = sc, f.id

    if best_id is None or best_sc < min_thr:
        return None, best_sc

    # HARD GUARD: çok sözcüklü faktörlerde yanlış pozitifleri kes
    fdef = next(f for f in factors if f.id == best_id)
    if not _hard_guard_terms(fdef, s.lower()):
        return None, best_sc

    return best_id, best_sc

def risk_from_text(base: Dict[str,int], s: str, pat: Dict[str, Any]) -> Tuple[int,int]:
    sev, lik = base["severity"], base["likelihood"]
    low = s.lower()
    if any(k in low for k in pat["risk_keywords"]["deadly"]):
        sev = min(5, sev+1)
    if any(k in low for k in pat["normative"]["periodicity"]):
        lik = min(5, lik+1)
    return sev, lik

# --------- Candidate factor extraction ------
def extract_candidate_phrase(s: str, pat: Dict[str, Any]) -> str:
    low = s.lower()

    # hukuki/genel cümleleri peşinen ele
    if any(b in low for b in pat.get("candidate_ban", [])):
        return ""

    verbs = pat.get("candidate_verbs", [])
    if not any(v in low for v in verbs):
        return ""

    vpat = r"|".join([re.escape(v) for v in verbs])
    m = re.search(rf"([A-Za-zÇĞİÖŞÜçğişöü0-9\-/\(\)\s]{{4,120}}?)\s+(?:{vpat})\b", s, flags=re.IGNORECASE)
    if not m:
        return ""

    chunk = normalize_space(m.group(1))
    # madde/çizelge vb. kalıntıları at
    chunk = re.sub(r"\b(Madde|MADDE|Çizelge|Ek[-\s]?\w+).*$", "", chunk).strip()
    if not chunk:
        return ""

    # beyaz listedeki bir "donanım/varlık" geçsin ya da fallback'lerden biri
    entities  = [e.lower() for e in pat.get("domain_entities", [])]
    fallbacks = [e.lower() for e in pat.get("entity_fallbacks", [])]
    clow = chunk.lower()
    if not any(ent in clow for ent in entities) and not any(fb in clow for fb in fallbacks):
        return ""

    # stopwords + son 2–6 kelime
    stops = set(pat.get("candidate_stopwords", []))
    toks = [t for t in re.split(r"[^\wçğıöşüÇĞİÖŞÜ\-]+", chunk) if t]
    toks = [t for t in toks if t.lower() not in stops and len(t) > 2]
    if len(toks) < 2:
        return ""

    cand = " ".join(toks[-6:])
    if any(b in cand.lower() for b in pat.get("candidate_ban", [])):
        return ""
    return cand

# ---- Canonicalization & whitelist ----------
def canonicalize_candidate(cand: str, pat: Dict[str, Any]) -> str:
    c = cand.lower().strip()
    # PDF kaynaklı "i̇ ş" -> "iş" gibi ayrılmaları toparla
    import unicodedata
    c = unicodedata.normalize("NFKD", c).replace("\u0307", "")
    c = unicodedata.normalize("NFC", c)
    c = re.sub(r'\bi\s+ş', 'iş', c)

    # 1) Önce alias haritası
    aliases = pat.get("promotion_aliases", {}) or {}
    if c in aliases:
        return aliases[c].lower()

    # 2) Özel bileşik yakalamalar
    pairs = [
        (r'\basansör\b.*\bkuyu.*\bbaca\b', 'asansör kuyusu havalandırma bacası'),
        (r'\bhidrant\b.*\bvana\b',         'hidrant hat kesme vanası'),
        (r'\byangın\b.*\bpomp',            'yangın pompası'),
        (r'\bbasınçlandırma\b.*\bfan\b.*\balgılayıcı', 'basınçlandırma fanı dış hava emiş algılayıcısı'),
        (r'\bsabit\b.*\bmonitör',          'sabit monitör'),
        (r'\bacil\b.*\bçıkış\b.*\bişaret', 'acil çıkış kapısı işaretlemesi'),
    ]
    for rx, name in pairs:
        if re.search(rx, c):
            return name

    # 3) Domain entity içeren en yakın bileşiği koru (son 3–4 kelime)
    toks = [t for t in re.split(r"[^\wçğıöşü\-]+", c) if t]
    if any(ent in c for ent in [e.lower() for e in pat.get("domain_entities", [])]):
        tail = " ".join(toks[-4:]) if len(toks) >= 4 else " ".join(toks)
        return tail.strip()

    # 4) Aşırı kısaltma yapma: en az 2, tercihen 3 kelime bırak
    if len(toks) >= 3:
        return " ".join(toks[-3:]).strip()
    if len(toks) == 2:
        return " ".join(toks)
    return toks[0] if toks else c

def is_whitelisted_factor(name: str, pat: Dict[str, Any]) -> bool:
    n = name.lower()
    wl = [w.lower() for w in pat.get("promotion_whitelist", [])]
    return any(w in n or n in w for w in wl)

# ------------ Aggregation helpers -----------
def add_row_uniq(rows_uniq, row_key, row):
    # aynı (type,factor,durum) için tek kayıt kalsın; en iyi confidence + kaynakları birleştir
    if row_key not in rows_uniq:
        rows_uniq[row_key] = row
        return
    old = rows_uniq[row_key]
    if row["confidence"] > old["confidence"]:
        old.update({
            "evidence_snippet": row["evidence_snippet"],
            "source_file": row["source_file"],
            "confidence": row["confidence"]
        })
    srcs = set([s.strip() for s in (old.get("source_files","")+ ";" + row["source_file"]).split(";") if s.strip()])
    old["source_files"] = "; ".join(sorted(srcs))

def key_terms(text: str, extra_stops=None):
    if extra_stops is None: extra_stops = set()
    t = text.lower()
    toks = re.split(r"[^\wçğıöşü]+", t)
    toks = [w for w in toks if w and w not in extra_stops and len(w) > 2]
    uniq = []
    for w in toks:
        if w not in uniq:
            uniq.append(w)
    return uniq[-5:] if len(uniq) >= 2 else uniq

def choose_type(candidate: str, pat: Dict[str, Any]) -> str:
    # önce patterns.yaml -> type_keywords dene
    tk = pat.get("type_keywords", {})
    ck = candidate.lower()
    best_type, best_hits = None, 0
    for t_id, words in tk.items():
        hits = sum(1 for w in words if w.lower() in ck)
        if hits > best_hits:
            best_type, best_hits = t_id, hits
    if best_type:
        return best_type
    # basit sezgisel yedek
    if any(w in ck for w in ["yangın","hidrant","sprinkler","tüp","alarm","yönlendirme","duman"]):
        return "yangin"
    if any(w in ck for w in ["duş","lavabo","tuvalet","el yıkama","dolap"]):
        return "hijyen"
    if any(w in ck for w in ["asbest","kimyasal","gaz dedektörü"]):
        return "kimyasal"
    return "acil_durum"

def already_exists(tax, name):
    lname = name.strip().lower()
    for t in tax.get("types", []):
        for f in t.get("factors", []):
            if f["name"].strip().lower() == lname:
                return True
            if any(s.strip().lower() == lname for s in f.get("synonyms", [])):
                return True
    return False

def ensure_type(tax, type_id, type_name):
    for t in tax["types"]:
        if t["id"] == type_id:
            return
    tax["types"].append({"id": type_id, "name": type_name, "factors": []})

def add_factor(tax, type_id, name, must_terms):
    type_name = next((t["name"] for t in tax["types"] if t["id"] == type_id), None)
    if not type_name:
        type_name = {"yangin":"Yangın","acil_durum":"Acil Durum","hijyen":"Hijyen ve Tesisler","kimyasal":"Kimyasallar / Asbest"}.get(type_id, type_id)
        tax["types"].append({"id": type_id, "name": type_name, "factors": []})

    base_id = slugify(name)
    fid = base_id
    all_ids = {f["id"] for t in tax["types"] for f in t.get("factors", [])}
    k = 2
    while fid in all_ids:
        fid = f"{base_id}_{k}"
        k += 1

    durum_templates = [
        {"id":"yok","title": f"{name} yok","suggest": f"{name} kurulmalı/sağlanmalı ve uygun konumda bulundurulmalıdır."},
        {"id":"periyodik_kontrol_yok","title": f"{name} periyodik kontrolü yok","suggest": f"{name} için periyodik kontrol/test planı oluşturulmalı ve kayıt altına alınmalıdır."},
        {"id":"standard_uygunsuz","title": f"{name} standarda/şarta uygun değil","suggest": f"{name} ilgili standart/şartlara uygun hale getirilmelidir."},
        {"id":"uygunsuz_konum","title": f"{name} uygunsuz konumda","suggest": f"{name} görünürlük/erişilebilirlik ve mevzuat gerekliliklerine uygun konumlandırılmalıdır."}
    ]
    factor = {
        "id": fid,
        "name": name,
        "synonyms": [name],
        "must_terms": must_terms[:6],
        "base_risk": {"severity": 3, "likelihood": 3},
        "durum_templates": durum_templates
    }
    for t in tax["types"]:
        if t["id"] == type_id:
            t["factors"].append(factor)
            return factor
    return None

# ---------------- MAIN ----------------------
def main():
    factors, pat, tax = load_rules()
    # Taksonomiden entity genişletme
    expand_domain_entities_from_tax(pat, factors)

    model = SentenceTransformer(EMB_MODEL)
    emb_mat, idx_map = build_factor_index(model, factors)

    thr = pat.get("match_thresholds", {})
    FACTOR_MIN = float(thr.get("factor_min", 0.55))
    NORM_MIN = float(thr.get("normative_min", 1.0))

    files = sorted(glob.glob(os.path.join(DOCS_DIR, "*.pdf")) + glob.glob(os.path.join(DOCS_DIR, "*.txt")))
    rows_uniq = {}
    # cand_agg: kanonik ada göre biriktir
    cand_agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"docs": set(), "total": 0, "evidence": None, "best_conf": 0.0})

    for fp in files:
        raw = read_text(fp)
        if not raw:
            continue
        txt = strip_nonrule_sections(raw, pat["normative"]["exclude_sections"])
        sents = split_sentences(txt, pat["normative"]["measurement_units"])

        for s in sents:
            nsc = normative_score(s, pat)

            def _add_cand_from_sentence(sent: str, base_conf: float):
                raw_c = extract_candidate_phrase(sent, pat)
                if not raw_c:
                    return
                canon = canonicalize_candidate(raw_c, pat)
                if not canon:
                    return
                info = cand_agg[canon]
                info["docs"].add(os.path.basename(fp))
                info["total"] += 1
                if not info["evidence"]:
                    info["evidence"] = sent[:400]
                # belge sayısı arttıkça ufak bonus
                doc_bonus = 0.02 * max(0, len(info["docs"]) - 1)
                info["best_conf"] = max(info["best_conf"], min(0.95, base_conf + doc_bonus))

            if nsc < NORM_MIN:
                _add_cand_from_sentence(s, 0.65)
                continue

            fid, fsc = factor_match(s, model, emb_mat, idx_map, factors, min_thr=FACTOR_MIN)
            if not fid:
                _add_cand_from_sentence(s, min(0.9, 0.7 + 0.05*nsc))
                continue

            # bilinen faktör → durum üret
            fdef = next(f for f in factors if f.id == fid)
            low = s.lower()
            durums = []
            for rule in pat["durum_rules"]:
                if any(k in low for k in rule["if_any_of"]):
                    for d in rule["propose"]:
                        tmpl = next((t for t in fdef.durum_templates if t["id"]==d), None)
                        if tmpl: durums.append(tmpl)
            if not durums:
                continue

            sev, lik = risk_from_text(fdef.base_risk, s, pat)
            conf = round(min(0.99, 0.5*nsc + 0.5*fsc), 3)
            type_name = next(t["name"] for t in tax["types"] if any(ff["id"]==fid for ff in t["factors"]))
            for d in durums:
                row = {
                    "type": type_name,
                    "factor": fdef.name,
                    "durum_id": d["id"],
                    "durum": d["title"],
                    "risk_likelihood": lik,
                    "risk_severity": sev,
                    "suggestion": d["suggest"],
                    "evidence_snippet": s[:400],
                    "source_file": os.path.basename(fp),
                    "source_files": os.path.basename(fp),
                    "confidence": conf
                }
                key = (row["type"], row["factor"], row["durum"])
                add_row_uniq(rows_uniq, key, row)

    # ----- write discover.csv (unique) -----
    out_csv = os.path.join(OUT_DIR, "discover.csv")
    cols = ["type","factor","durum_id","durum","risk_likelihood","risk_severity",
            "suggestion","evidence_snippet","source_file","source_files","confidence"]
    try:
        with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
            for r in rows_uniq.values(): w.writerow(r)
    except PermissionError:
        print("! discover.csv açıksa kapatıp tekrar dener misin?")
        raise

    # ----- aggregate and write new_factor_candidates.csv -----
    cand_csv = os.path.join(OUT_DIR, "new_factor_candidates.csv")
    if cand_agg:
        with open(cand_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["candidate_factor","evidence","source_files","doc_count","total_count","confidence","needs_mapping"])
            w.writeheader()
            for name, info in cand_agg.items():
                w.writerow({
                    "candidate_factor": name,  # kanonik
                    "evidence": info["evidence"] or "",
                    "source_files": "; ".join(sorted(info["docs"])),
                    "doc_count": len(info["docs"]),
                    "total_count": info["total"],
                    "confidence": round(info["best_conf"], 3),
                    "needs_mapping": True
                })

    print(f"✓ Adaylar: {out_csv} ({len(rows_uniq)} kayıt)")
    if cand_agg:
        print(f"✓ Yeni faktör adayları: {cand_csv} ({len(cand_agg)} kayıt)")

    # ----- AUTO PROMOTE -----
    if AUTO_PROMOTE and cand_agg:
        auto = pat.get("autopromo", {})
        min_conf = float(auto.get("min_confidence", 0.80))
        min_docs = int(auto.get("min_doc_count", 2))
        max_new = int(auto.get("max_new_per_run", 20))
        wl_conf = float(auto.get("whitelist_min_confidence", 0.72))
        wl_docs = int(auto.get("whitelist_min_doc_count", 1))

        def should_promote(name: str, info: dict) -> bool:
            dc = len(info.get("docs", []))
            conf = info.get("best_conf", 0.0)
            if is_whitelisted_factor(name, pat):
                return (conf >= wl_conf) and (dc >= wl_docs) and (not already_exists(tax, name))
            return (conf >= min_conf) and (dc >= min_docs) and (not already_exists(tax, name))

        pending = [(c, i) for c, i in cand_agg.items() if should_promote(c, i)]
        # en güvenilirleri önce ekle
        pending = sorted(pending, key=lambda x: (-x[1]["best_conf"], -len(x[1]["docs"])))[:max_new]

        if not pending:
            print("Auto-promote: eşik üstü aday yok.")
            return

        if PROMOTE_CONFIRM:
            print("\nAuto-promote adayları:")
            for c, info in pending:
                tag = " [WL]" if is_whitelisted_factor(c, pat) else ""
                print(f"  - {c}{tag} | conf={info['best_conf']:.2f} | docs={len(info['docs'])}")
            ok = input("Bu adayları otomatik faktöre terfi edeyim mi? [y/N]: ").strip().lower()
            if ok not in ("y","yes","evet"):
                print("Auto-promote iptal edildi.")
                return

        promoted = 0
        with open(AUDIT_LOG, "a", encoding="utf-8") as audit:
            for cand, info in pending:
                t_id = choose_type(cand, pat)
                terms = key_terms(cand, extra_stops=set(pat.get("candidate_stopwords", [])))
                add_factor(tax, t_id, cand, terms)
                promoted += 1
                audit.write(f"[PROMOTE] {cand} | type={t_id} | docs={len(info['docs'])} | conf={info['best_conf']:.3f}\n")

        with open(RULES_TAX, "w", encoding="utf-8") as f:
            yaml.safe_dump(tax, f, allow_unicode=True, sort_keys=False)

        print(f"Auto-promote: {promoted} yeni faktör taxonomy.yaml’a eklendi.")

if __name__ == "__main__":
    main()
