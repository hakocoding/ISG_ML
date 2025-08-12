# train_sp.py
import os, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "intfloat/multilingual-e5-small")

def embed(model, texts):
    return model.encode(["query: "+t for t in texts],
                        convert_to_numpy=True, normalize_embeddings=True,
                        show_progress_bar=True).astype(np.float32)

def train_and_eval(X, y, name):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = LogisticRegression(max_iter=300, multi_class="multinomial")
    clf.fit(Xtr, ytr)
    print(f"\n[{name}]")
    print(classification_report(yte, clf.predict(Xte)))
    return clf

def main():
    df = pd.read_csv("sp_train.csv").dropna()
    print("Toplam örnek:", len(df))
    model = SentenceTransformer(MODEL_NAME)
    X = embed(model, df["text"].astype(str).tolist())

    sev = df["severity"].astype(int).values
    pos = df["possibility"].astype(int).values

    clf_sev = train_and_eval(X, sev, "SEVERITY")
    clf_pos = train_and_eval(X, pos, "POSSIBILITY")

    os.makedirs("sp_models", exist_ok=True)
    joblib.dump(clf_sev, "sp_models/severity_clf.joblib")
    joblib.dump(clf_pos, "sp_models/possibility_clf.joblib")
    print("Kaydedildi: sp_models/*.joblib")

if __name__ == "__main__":
    main()
