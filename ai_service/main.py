# main.py — ISG AI Suggest Service (eşleştirme + S/P tahmin)
import os
from typing import List, Optional, Dict, Any
from collections import defaultdict

import numpy as np
import pymysql
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# FAISS varsa kullan, yoksa sklearn fallback
USE_FAISS = True
try:
    import faiss  # type: ignore
except Exception:
    USE_FAISS = False
    from sklearn.neighbors import NearestNeighbors  # type: ignore

import joblib  # S/P modelleri için

load_dotenv()

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_USER = os.getenv("DB_USER", "root")
DB_PASS = os.getenv("DB_PASS", "")
DB_NAME = os.getenv("DB_NAME", "isg_data")

MODEL_NAME = os.getenv("MODEL_NAME", "intfloat/multilingual-e5-small")
TOP_K_DEFAULT = int(os.getenv("TOP_K", "3"))
THRESH_KIND = float(os.getenv("THRESH_KIND", "0.60"))
THRESH_FACTOR = float(os.getenv("THRESH_FACTOR", "0.60"))
THRESH_CURRENT = float(os.getenv("THRESH_CURRENT", "0.60"))

app = FastAPI(title="ISG AI Suggest Service")

# ---------- DB helpers ----------
def db():
    return pymysql.connect(
        host=DB_HOST, user=DB_USER, password=DB_PASS, database=DB_NAME,
        charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor
    )

def fetchall(sql, params=None):
    con = db()
    try:
        with con.cursor() as cur:
            cur.execute(sql, params or ())
            return cur.fetchall()
    finally:
        con.close()

def execute(sql, params=None):
    con = db()
    try:
        with con.cursor() as cur:
            cur.execute(sql, params or ())
        con.commit()
    finally:
        con.close()

# ---------- Model & Index state ----------
model: SentenceTransformer = None
clf_sev = None  # joblib mod
clf_pos = None  # joblib mod

kinds = []
kinds_vec = None
kinds_ix = None

factors_by_kind: Dict[int, Dict[str, Any]] = {}
currents_by_factor: Dict[int, Dict[str, Any]] = {}

def encode_texts(texts: List[str], is_query=False) -> np.ndarray:
    prefix = "query: " if is_query else "passage: "
    emb = model.encode(
        [prefix + (t or "").strip() for t in texts],
        convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )
    return emb.astype(np.float32)

def build_ip_index(vecs: np.ndarray):
    if USE_FAISS:
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs.astype(np.float32))
        return index
    else:
        nn = NearestNeighbors(metric="cosine")
        nn.fit(vecs.astype(np.float32))
        return nn

def search_index(qv: np.ndarray, index, rows: List[Dict[str, Any]], top_k: int):
    out = []
    if USE_FAISS:
        D, I = index.search(qv, top_k)
        for j, idx in enumerate(I[0]):
            if 0 <= idx < len(rows):
                out.append({"id": rows[idx]["id"], "name": rows[idx]["name"], "score": float(D[0][j])})
    else:
        dists, idxs = index.kneighbors(qv, n_neighbors=min(top_k, len(rows)))
        for j, idx in enumerate(idxs[0]):
            sim = 1.0 - float(dists[0][j])  # cosine similarity
            out.append({"id": rows[idx]["id"], "name": rows[idx]["name"], "score": sim})
    return out

def build_indexes():
    global kinds, kinds_vec, kinds_ix, factors_by_kind, currents_by_factor

    kinds = fetchall("SELECT id, name FROM kinds ORDER BY id")
    kind_names = [k["name"] for k in kinds]
    kinds_vec = encode_texts(kind_names, is_query=False)
    kinds_ix = build_ip_index(kinds_vec)

    rows_f = fetchall("SELECT id, kind_id, name FROM factors ORDER BY id")
    grp_f = defaultdict(list)
    for r in rows_f: grp_f[r["kind_id"]].append(r)
    factors_by_kind = {}
    for kind_id, items in grp_f.items():
        names = [x["name"] for x in items]
        vecs = encode_texts(names, is_query=False)
        ix = build_ip_index(vecs)
        factors_by_kind[kind_id] = {"rows": items, "index": ix}

    rows_c = fetchall("SELECT id, factor_id, name FROM currents ORDER BY id")
    grp_c = defaultdict(list)
    for r in rows_c: grp_c[r["factor_id"]].append(r)
    currents_by_factor = {}
    for factor_id, items in grp_c.items():
        names = [x["name"] for x in items]
        vecs = encode_texts(names, is_query=False)
        ix = build_ip_index(vecs)
        currents_by_factor[factor_id] = {"rows": items, "index": ix}

# ---------- Schemas ----------
class Candidate(BaseModel):
    id: int
    name: str
    score: float

class LevelResult(BaseModel):
    selected_id: Optional[int] = None
    candidates: List[Candidate] = []

class SuggestRequest(BaseModel):
    text: str
    top_k: Optional[int] = TOP_K_DEFAULT
    kind_id: Optional[int] = None
    factor_id: Optional[int] = None

class SuggestResponse(BaseModel):
    kind: LevelResult
    factor: LevelResult
    current: LevelResult

class SPPredictReq(BaseModel):
    text: str

class SPPredictRes(BaseModel):
    severity: int
    possibility: int

class ClassifyResponse(BaseModel):
    kind: LevelResult
    factor: LevelResult
    current: LevelResult
    severity_pred: int
    possibility_pred: int

class Feedback(BaseModel):
    scope: str
    canonical_id: int
    text: str
    confidence: Optional[float] = None
    source: Optional[str] = "user"

# ---------- Startup ----------
@app.on_event("startup")
def _startup():
    global model, clf_sev, clf_pos
    model = SentenceTransformer(MODEL_NAME)
    build_indexes()
    # S/P modellerini (varsa) yükle
    try:
        clf_sev = joblib.load("sp_models/severity_clf.joblib")
        clf_pos = joblib.load("sp_models/possibility_clf.joblib")
        print("SP modelleri yüklendi.")
    except Exception:
        clf_sev = None
        clf_pos = None
        print("SP modelleri bulunamadı; heuristik kullanılacak.")

# ---------- Endpoints ----------
@app.get("/health")
def health():
    return {
        "ok": True, "faiss": USE_FAISS,
        "kinds": len(kinds),
        "factor_groups": len(factors_by_kind),
        "current_groups": len(currents_by_factor),
        "sp_models": bool(clf_sev and clf_pos)
    }

def _suggest_core(text: str, top_k: int):
    qv = encode_texts([text], is_query=True)
    # kind
    kind_cands = search_index(qv, kinds_ix, kinds, top_k)
    selected_kind_id = None
    if kind_cands and kind_cands[0]["score"] >= THRESH_KIND:
        selected_kind_id = kind_cands[0]["id"]

    # factor
    factor_cands = []
    selected_factor_id = None
    if selected_kind_id and selected_kind_id in factors_by_kind:
        g = factors_by_kind[selected_kind_id]
        factor_cands = search_index(qv, g["index"], g["rows"], top_k)
        if factor_cands and factor_cands[0]["score"] >= THRESH_FACTOR:
            selected_factor_id = factor_cands[0]["id"]

    # current
    current_cands = []
    selected_current_id = None
    if selected_factor_id and selected_factor_id in currents_by_factor:
        g = currents_by_factor[selected_factor_id]
        current_cands = search_index(qv, g["index"], g["rows"], top_k)
        if current_cands and current_cands[0]["score"] >= THRESH_CURRENT:
            selected_current_id = current_cands[0]["id"]

    def to_lvl(sel, cands):
        return LevelResult(
            selected_id=sel,
            candidates=[Candidate(**c) for c in cands]
        )
    return to_lvl(selected_kind_id, kind_cands), to_lvl(selected_factor_id, factor_cands), to_lvl(selected_current_id, current_cands)

@app.post("/suggest", response_model=SuggestResponse)
def suggest(req: SuggestRequest):
    k, f, c = _suggest_core(req.text, req.top_k or TOP_K_DEFAULT)
    return SuggestResponse(kind=k, factor=f, current=c)

def _heuristic_sp(text: str) -> (int, int):
    t = (text or "").lower()
    sev, pos = 3, 3
    neg = any(w in t for w in ["yok", "bulunmuyor", "eksik", "uygunsuz"])
    bakım = any(w in t for w in ["periyodik", "bakım", "servis"])
    eğitim = "eğitim" in t
    yangın = "yangın" in t
    yetersiz = "yetersiz" in t
    güncel_degil = "güncel değil" in t or "yenilenmeli" in t

    if yetersiz or neg:
        sev = 4; pos = 4
    if yangın and neg:
        sev = max(sev, 4); pos = max(pos, 4)
    if bakım:
        sev = max(sev, 3); pos = max(pos, 3)
    if eğitim and güncel_degil:
        sev = max(sev, 3); pos = max(pos, 3)
    return sev, pos

@app.post("/sp_predict", response_model=SPPredictRes)
def sp_predict(req: SPPredictReq):
    if clf_sev is not None and clf_pos is not None:
        v = encode_texts([req.text], is_query=True)
        sev = int(clf_sev.predict(v)[0])
        pos = int(clf_pos.predict(v)[0])
        return SPPredictRes(severity=sev, possibility=pos)
    # Heuristik fallback
    sev, pos = _heuristic_sp(req.text)
    return SPPredictRes(severity=sev, possibility=pos)

@app.post("/classify", response_model=ClassifyResponse)
def classify(req: SuggestRequest):
    k, f, c = _suggest_core(req.text, req.top_k or TOP_K_DEFAULT)
    sp = sp_predict(SPPredictReq(text=req.text))
    return ClassifyResponse(kind=k, factor=f, current=c,
                            severity_pred=sp.severity, possibility_pred=sp.possibility)

@app.post("/feedback")
def feedback(fb: Feedback):
    scope = fb.scope.lower()
    if scope not in ("kind","factor","current"):
        return {"ok": False, "error": "scope must be kind|factor|current"}
    execute(
        """INSERT INTO aliases (scope, canonical_id, text, source, confidence)
           VALUES (%s,%s,%s,%s,%s)
           ON DUPLICATE KEY UPDATE canonical_id=VALUES(canonical_id),
                                   source=VALUES(source),
                                   confidence=VALUES(confidence)""",
        (scope, fb.canonical_id, fb.text.strip(), fb.source, fb.confidence or 1.0)
    )
    return {"ok": True}

@app.post("/refresh")
def refresh():
    build_indexes()
    return {"ok": True}
