# build_discover_v2.py — kural tabanlı aday + düşük gürültülü "yeni faktör" önerisi
import os, re, glob, csv
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from pdfminer.high_level import extract_text
from rapidfuzz import fuzz
import yaml
from sentence_transformers import SentenceTransformer, util

EMB_MODEL = os.getenv("EMB_MODEL", "intfloat/multilingual-e5-small")
DOCS_DIR  = os.getenv("DOCS_DIR", "docs")
OUT_DIR   = os.getenv("OUT_DIR", "out")
os.makedirs(OUT_DIR, exist_ok=True)

TR_STOP = set("""
ve veya ve/veya ile için gibi olan olarak ilgili uygun gerekli göre karşı yer yerleştir kon konul yerleştiril tesis edil sağlan
bir bu şu da de ki mi mı mu mü en az her ayda yılda haftada
""".split())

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
        if len(s) < 25:
            continue
        digit_ratio = sum(ch.isdigit() for ch in s) / max(1, len(s))
        if digit_ratio > 0.25 and not re.search(r"\b(mm|cm|m|kg|kV|dB|l/dak|adet|%)\b", s.lower()):
            continue
        out.append(s)
    return out

@dataclass
class FactorDef:
    id: str
    name: str
    synonyms: List[str]
    base_risk: Dict[str, int]
    durum_templates: List[Dict[str, str]]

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

    # taksonomi faktör adlarını tek sette topla (yeni-faktör filtresi için)
    tax_factor_names = set([fx.name.lower() for fx in factors])

    return factors, pat, tax, tax_factor_names

def build_factor_index(model, factors: List[FactorDef], pat: Dict[str, Any]):
    # Embedding
    names = []
    for f in factors:
        names += [f.name] + f.synonyms
    embs = model.encode(["passage: "+n for n in names], normalize_embeddings=True)
    idx = {}
    k = 0
    for f in factors:
        n = 1 + len(f.synonyms)
        idx[f.id] = list(range(k, k+n))
        k += n

    # Lexical gate: güçlü anahtar kelimeler (ban listesi uygulanır)
    ban = set([w.lower() for w in pat.get("lexical_ban", [])])
    lex = {}
    for f in factors:
        toks = set()
        for syn in [f.name] + f.synonyms:
            for tok in re.findall(r"[A-Za-zÇĞİÖŞÜçğişöü0-9\-]+", syn.lower()):
                if len(tok) >= 3 and tok not in TR_STOP and tok not in ban:
                    toks.add(tok)
        pairs = []
        for tok in sorted(toks, key=len, reverse=True):
            pairs.append((tok, re.compile(rf"\b{re.escape(tok)}\b", re.IGNORECASE)))
        lex[f.id] = pairs
    return embs, idx, lex

def normative_score(s: str, pat: Dict[str, Any]) -> float:
    low = s.lower()
    score = 0.0
    for w in pat["normative"]["obligation"]:
        if w in low: score += 1.0
    for w in pat["normative"]["prohibition"]:
        if w in low: score += 1.2
    for w in pat["normative"]["periodicity"]:
        if w in low: score += 0.7
    return score

def hard_keyword_hit(s: str, lex_pairs: List[Tuple[str, re.Pattern]]) -> Tuple[bool, str, int]:
    for tok, rgx in lex_pairs:
        m = rgx.search(s)
        if m:
            return True, tok, m.start()
    return False, "", -1

def factor_match(s: str, model, emb_mat, idx_map, lex_map, factor_list: List[FactorDef]) -> Tuple[str, float, str]:
    candidates = []
    for f in factor_list:
        hit, tok, pos = hard_keyword_hit(s, lex_map[f.id])
        if not hit:
            continue
        candidates.append((f, tok))
    if not candidates:
        return None, 0.0, ""

    q = model.encode("query: "+s, normalize_embeddings=True)
    best_id, best_sc, best_tok = None, 0.0, ""
    for f, tok in candidates:
        fuzzy = max([fuzz.token_set_ratio(s, syn) for syn in ([f.name]+f.synonyms)]) / 100.0
        eidx = idx_map[f.id]
        sim = float(util.cos_sim(q, emb_mat[eidx]).max())
        sc = 0.55*fuzzy + 0.45*sim
        if sc > best_sc:
            best_sc, best_id, best_tok = sc, f.id, tok
    return best_id, best_sc, best_tok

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

def extract_evidence_snippet(s: str, hit_kw: str, pad: int = 90) -> str:
    low = s.lower()
    i = low.find(hit_kw.lower())
    if i == -1:
        return s[:400]
    start = max(0, i - pad)
    end   = min(len(s), i + len(hit_kw) + pad)
    return s[start:end].strip()

# --------- Yeni faktör önerisi (düşük gürültü) -------------
def candidate_from_sentence(s: str, pat: Dict[str, Any], tax_factor_names: set) -> List[Dict[str,Any]]:
    out = []
    low = s.lower()

    # 1) Önce candidate_map eşleşmeleri (yüksek güven)
    cmap = pat.get("candidate_map", {})
    for canon, pat_list in cmap.items():
        if canon.lower() in tax_factor_names:
            # zaten taksonomide var; yeni-faktör diye önermiyoruz
            continue
        for p in pat_list:
            rgx = re.compile(p, re.IGNORECASE)
            m = rgx.search(s)
            if m:
                snip = extract_evidence_snippet(s, m.group(0))
                out.append({
                    "candidate_factor": canon,
                    "evidence": snip[:400],
                    "confidence": 0.85,
                    "needs_mapping": True
                })
                break  # aynı canon için tekrar ekleme

    if out:
        return out

    # 2) candidate_heads + normatif fiil yan yana ise (orta güven)
    heads = [h for h in pat.get("candidate_heads", []) if h.lower() not in tax_factor_names]
    if heads:
        h_rgx = re.compile(r"(" + "|".join([re.escape(h) for h in heads]) + r")", re.IGNORECASE)
        v_rgx = re.compile(r"(olmalıdır|bulundurulur|bulundurulmalıdır|tesis edilir|yapılır|sağlanır|uygulanır|konulur|yerleştirilir|yasaktır)", re.IGNORECASE)
        mh = h_rgx.search(s)
        mv = v_rgx.search(s)
        if mh and mv and abs(mh.start() - mv.start()) < 80:
            canon = mh.group(1)
            snip = extract_evidence_snippet(s, mh.group(1))
            out.append({
                "candidate_factor": canon.strip().capitalize(),
                "evidence": snip[:400],
                "confidence": 0.78,
                "needs_mapping": True
            })

    return out

def main():
    factors, pat, tax, tax_factor_names = load_rules()
    model = SentenceTransformer(EMB_MODEL)
    emb_mat, idx_map, lex_map = build_factor_index(model, factors, pat)

    files = sorted(glob.glob(os.path.join(DOCS_DIR, "*.pdf")) + glob.glob(os.path.join(DOCS_DIR, "*.txt")))
    best_rows: Dict[Tuple[str,str,str], Dict[str,Any]] = {}  # global dedup: (type,factor,durum_id)
    new_factor_candidates: Dict[str, Dict[str,Any]] = {}     # dedup by candidate_factor

    for fp in files:
        try:
            raw = read_text(fp)
        except Exception as e:
            print("[WARN]", fp, e); 
            continue
        txt = strip_nonrule_sections(raw, pat["normative"]["exclude_sections"])
        sents = split_sentences(txt)

        for s in sents:
            nsc = normative_score(s, pat)
            if nsc < 1.0:
                continue

            # 1) Mevcut faktör adayları
            fid, fsc, hit_kw = factor_match(s, model, emb_mat, idx_map, lex_map, factors)
            if fid and fsc >= 0.62:
                fdef = next(f for f in factors if f.id == fid)
                durums = propose_durum(s, fdef, pat)
                if durums:
                    sev, lik = risk_from_text(fdef.base_risk, s, pat)
                    nsc_norm = min(1.0, nsc / 3.0)
                    conf = round(0.6*fsc + 0.4*nsc_norm, 3)
                    typ_name = next(t["name"] for t in tax["types"] if any(ff["id"]==fid for ff in t["factors"]))
                    src = os.path.basename(fp)
                    snippet = extract_evidence_snippet(s, hit_kw)

                    for d in durums:
                        key = (typ_name, fdef.name, d["durum_id"])
                        row = {
                            "type": typ_name,
                            "factor": fdef.name,
                            "durum_id": d["durum_id"],
                            "durum": d["title"],
                            "risk_likelihood": lik,
                            "risk_severity": sev,
                            "suggestion": d["suggest"],
                            "evidence_snippet": snippet[:400],
                            "source_file": src,     # birincil (yüksek güvenli) kaynak
                            "source_files": src,    # birikmeli liste
                            "confidence": conf
                        }
                        if key not in best_rows or conf > best_rows[key]["confidence"]:
                            best_rows[key] = row
                        else:
                            # kaynağı ekle
                            if src not in best_rows[key]["source_files"]:
                                best_rows[key]["source_files"] += f"; {src}"

                continue  # mevcut faktör bulunduysa yeni-faktör aramaya gerek yok

            # 2) Yeni faktör adayları (yalnızca taksonomide yoksa)
            for cand in candidate_from_sentence(s, pat, tax_factor_names):
                # aynı ismi tekilleştir
                name = cand["candidate_factor"]
                if name not in new_factor_candidates or cand["confidence"] > new_factor_candidates[name]["confidence"]:
                    cand_row = {
                        "candidate_factor": name,
                        "evidence": cand["evidence"],
                        "source_file": os.path.basename(fp),
                        "confidence": cand["confidence"],
                        "needs_mapping": True
                    }
                    new_factor_candidates[name] = cand_row

    # çıktı: discover
    out_csv = os.path.join(OUT_DIR, "discover.csv")
    cols = ["type","factor","durum_id","durum","risk_likelihood","risk_severity",
            "suggestion","evidence_snippet","source_file","source_files","confidence"]
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in best_rows.values(): w.writerow(r)

    print(f"✓ Adaylar: {out_csv} ({len(best_rows)} kayıt)")

    # çıktı: new_factor_candidates
    if new_factor_candidates:
        cand_csv = os.path.join(OUT_DIR, "new_factor_candidates.csv")
        ccols = ["candidate_factor","evidence","source_file","confidence","needs_mapping"]
        with open(cand_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ccols); w.writeheader()
            for r in new_factor_candidates.values(): w.writerow(r)
        print(f"✓ Yeni faktör adayları: {cand_csv} ({len(new_factor_candidates)} kayıt)")

if __name__ == "__main__":
    main()
