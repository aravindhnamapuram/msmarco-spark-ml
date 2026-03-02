import os, json
import numpy as np
import matplotlib.pyplot as plt

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix

PRED_DIR = "results/preds"
FIG_DIR = "results/figures"
SK_JSON = "results/metrics/sklearn_baseline.json"

os.makedirs(FIG_DIR, exist_ok=True)

spark = SparkSession.builder.master("local[*]").appName("PlotMetrics").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

def load_pred_parquet(name):
    path = os.path.join(PRED_DIR, f"{name}_pred_sample.parquet")
    df = spark.read.parquet(path)

  
    y = np.array([int(r["label"]) for r in df.select("label").collect()])

  
    cols = df.columns
    if "probability" in cols:
        prob = df.select("probability").collect()
        score = np.array([float(r["probability"][1]) for r in prob])
    else:
        rp = df.select("rawPrediction").collect()
       
        score = []
        for r in rp:
            v = r["rawPrediction"]
            try:
                score.append(float(v[1]))
            except Exception:
                score.append(float(v))
        score = np.array(score)

    
    yhat = np.array([int(r["prediction"]) for r in df.select("prediction").collect()])
    return y, yhat, score

def plot_roc(models):
    plt.figure()
    for m in models:
        y, yhat, score = load_pred_parquet(m)
        fpr, tpr, _ = roc_curve(y, score)
        plt.plot(fpr, tpr, label=m)
    plt.plot([0,1],[0,1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (MLlib models)")
    plt.legend()
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "roc_curve_mllib.png")
    plt.savefig(out, dpi=200)
    print("[SAVED]", out)

def plot_pr(models):
    plt.figure()
    for m in models:
        y, yhat, score = load_pred_parquet(m)
        prec, rec, _ = precision_recall_curve(y, score)
        plt.plot(rec, prec, label=m)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve (MLlib models)")
    plt.legend()
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "pr_curve_mllib.png")
    plt.savefig(out, dpi=200)
    print("[SAVED]", out)

def plot_confusion(models):
    for m in models:
        y, yhat, score = load_pred_parquet(m)
        cm = confusion_matrix(y, yhat)
        plt.figure()
        plt.imshow(cm)
        plt.title(f"Confusion Matrix: {m}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        for (i, j), val in np.ndenumerate(cm):
            plt.text(j, i, int(val), ha="center", va="center")
        plt.tight_layout()
        out = os.path.join(FIG_DIR, f"confusion_{m}.png")
        plt.savefig(out, dpi=200)
        print("[SAVED]", out)

def save_sklearn_summary():
    if not os.path.exists(SK_JSON):
        print("[WARN] sklearn baseline json not found:", SK_JSON)
        return
    with open(SK_JSON, "r") as f:
        d = json.load(f)

    txt = os.path.join(FIG_DIR, "sklearn_baseline_summary.txt")
    with open(txt, "w") as w:
        for k,v in d.items():
            w.write(f"{k}: {v}\n")
    print("[SAVED]", txt)


models = ["LogReg_CV", "LinearSVM_CV", "NaiveBayes", "FMClassifier"]

plot_roc(models)
plot_pr(models)
plot_confusion(["LogReg_CV", "LinearSVM_CV"]) 
save_sklearn_summary()

spark.stop()
