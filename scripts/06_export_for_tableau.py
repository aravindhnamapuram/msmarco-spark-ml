import os, json, glob
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

METRICS_JSONL = "results/metrics/mllib_metrics.jsonl"
SK_JSON = "results/metrics/sklearn_baseline.json"
PRED_DIR = "results/preds"
OUT_DIR = "tableau"

os.makedirs(OUT_DIR, exist_ok=True)


rows = []

if os.path.exists(METRICS_JSONL):
    with open(METRICS_JSONL, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            conf = d.get("confusion", {})
            d["tp"] = conf.get("tp")
            d["tn"] = conf.get("tn")
            d["fp"] = conf.get("fp")
            d["fn"] = conf.get("fn")
            d.pop("confusion", None)
            rows.append(d)

if os.path.exists(SK_JSON):
    with open(SK_JSON, "r") as f:
        d = json.load(f)
    conf = d.get("confusion", {})
    d["tp"] = conf.get("tp")
    d["tn"] = conf.get("tn")
    d["fp"] = conf.get("fp")
    d["fn"] = conf.get("fn")
    d.pop("confusion", None)
    rows.append(d)

metrics_df = pd.DataFrame(rows)
metrics_out = os.path.join(OUT_DIR, "model_metrics.csv")
metrics_df.to_csv(metrics_out, index=False)
print("[SAVED]", metrics_out)


spark = SparkSession.builder.master("local[*]").appName("ExportPredsNoScore").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

pred_files = glob.glob(os.path.join(PRED_DIR, "*_pred_sample.parquet"))
pred_rows = []

for pf in pred_files:
    model_name = os.path.basename(pf).replace("_pred_sample.parquet", "")
    sdf = spark.read.parquet(pf)

    out_df = (
        sdf.select(
            F.lit(model_name).alias("model"),
            F.col("label").cast("int").alias("label"),
            F.col("prediction").cast("int").alias("prediction")
        )
        .limit(20000)
    )

    pred_rows.append(out_df)

if pred_rows:
    all_preds = pred_rows[0]
    for r in pred_rows[1:]:
        all_preds = all_preds.unionByName(r)

    pred_out = os.path.join(OUT_DIR, "predictions_sample_csv")
    (
        all_preds.coalesce(1)
        .write.mode("overwrite")
        .option("header", True)
        .csv(pred_out)
    )
    print("[SAVED]", pred_out, "(open the single part-*.csv inside this folder in Tableau)")
else:
    print("[WARN] No prediction parquet files found in", PRED_DIR)

spark.stop()
