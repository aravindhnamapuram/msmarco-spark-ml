import time, json, os
import numpy as np

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from scipy.sparse import csr_matrix, vstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, accuracy_score,
    confusion_matrix, precision_score, recall_score
)

IN_DIR = "data/parquet/msmarco_features_tfidf_binary"
OUT_FILE = "results/metrics/sklearn_baseline.json"


N_TRAIN = int(os.environ.get("SK_TRAIN_N", "20000"))
N_TEST  = int(os.environ.get("SK_TEST_N", "5000"))

spark = SparkSession.builder.master("local[*]").appName("SklearnBaselineSparse").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

df = spark.read.parquet(IN_DIR).select("split","label","features")

train = (df.filter(F.col("split")=="train")
           .orderBy(F.rand(seed=42))
           .limit(N_TRAIN)
           .select("label","features"))

test  = (df.filter(F.col("split")=="dev")
           .orderBy(F.rand(seed=7))
           .limit(N_TEST)
           .select("label","features"))

def to_scipy_sparse(sdf):
    pdf = sdf.toPandas()
    y = pdf["label"].astype(int).to_numpy()

    
    rows = []
    for v in pdf["features"]:
        rows.append(csr_matrix((v.values, v.indices, [0, len(v.indices)]), shape=(1, v.size)))
    X = vstack(rows, format="csr")
    return X, y

print(f"[INFO] Converting train to sparse CSR (n={N_TRAIN})...")
X_train, y_train = to_scipy_sparse(train)
print(f"[INFO] Converting test to sparse CSR (n={N_TEST})...")
X_test, y_test = to_scipy_sparse(test)

spark.stop()

print("[INFO] Shapes:", X_train.shape, X_test.shape)

start = time.time()
clf = LogisticRegression(max_iter=300, n_jobs=-1)
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)
elapsed = time.time() - start

roc = roc_auc_score(y_test, proba)
pr  = average_precision_score(y_test, proba)
f1  = f1_score(y_test, pred)
acc = accuracy_score(y_test, pred)
prec = precision_score(y_test, pred, zero_division=0)
rec  = recall_score(y_test, pred, zero_division=0)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

record = {
    "model": "sklearn_LogReg_sparse_sampled",
    "train_n": int(N_TRAIN),
    "test_n": int(N_TEST),
    "roc_auc": float(roc),
    "pr_auc": float(pr),
    "f1": float(f1),
    "accuracy": float(acc),
    "precision": float(prec),
    "recall": float(rec),
    "confusion": {"tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)},
    "time_sec": float(elapsed),
    "note": "Single-node scikit-learn baseline using sampled data + sparse CSR to fit 8GB RAM."
}

os.makedirs("results/metrics", exist_ok=True)
with open(OUT_FILE, "w") as f:
    json.dump(record, f, indent=2)

print("[DONE] Saved:", OUT_FILE)
print(record)
