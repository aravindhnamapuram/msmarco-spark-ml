import os, time, json
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel
from pyspark.ml.classification import RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

IN_DIR = "data/parquet/msmarco_features_tfidf_binary"
OUT_METRICS = "results/metrics/mllib_metrics.jsonl"
OUT_PRED_DIR = "results/preds"

spark = (
    SparkSession.builder
    .appName("MSMARCO_Tree_Models_Fast")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .config("spark.executor.memory", "4g")
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)
spark.sparkContext.setCheckpointDir("/tmp/spark-checkpoints")
spark.sparkContext.setLogLevel("WARN")

os.makedirs("results/metrics", exist_ok=True)
os.makedirs(OUT_PRED_DIR, exist_ok=True)

df = spark.read.parquet(IN_DIR).select("split","label","features")
train = df.filter(F.col("split")=="train").select("label","features")
test  = df.filter(F.col("split")=="dev").select("label","features")

TREE_TRAIN_FRACTION = float(os.environ.get("TREE_TRAIN_FRACTION", "0.7"))
if TREE_TRAIN_FRACTION < 1.0:
    train = train.sample(False, TREE_TRAIN_FRACTION, seed=42)

train = train.persist(StorageLevel.MEMORY_AND_DISK)
test  = test.persist(StorageLevel.MEMORY_AND_DISK)

print("[INFO] Train rows:", train.count())
print("[INFO] Test rows :", test.count())

evaluator_auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
evaluator_pr  = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")
evaluator_f1  = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
evaluator_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")

def confusion_counts(pred_df):
    p = pred_df.select(F.col("label").cast("int").alias("y"),
                       F.col("prediction").cast("int").alias("yhat"))
    tp = p.filter("y=1 AND yhat=1").count()
    tn = p.filter("y=0 AND yhat=0").count()
    fp = p.filter("y=0 AND yhat=1").count()
    fn = p.filter("y=1 AND yhat=0").count()
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}

def fit_eval_no_cv(model_name, estimator):
    print(f"\n[MODEL] {model_name}")
    start = time.time()

    model = estimator.fit(train)
    pred = model.transform(test)

    auc = evaluator_auc.evaluate(pred)
    pr  = evaluator_pr.evaluate(pred)
    f1  = evaluator_f1.evaluate(pred)
    acc = evaluator_acc.evaluate(pred)
    cm  = confusion_counts(pred)

    elapsed = time.time() - start

    cols = ["label","prediction","rawPrediction"]
    if "probability" in pred.columns:
        cols.insert(2,"probability")

    pred_out = os.path.join(OUT_PRED_DIR, f"{model_name}_pred_sample.parquet")
    pred.select(*cols).limit(20000).write.mode("overwrite").parquet(pred_out)

    record = {
        "model": model_name,
        "auc_roc": float(auc),
        "auc_pr": float(pr),
        "f1": float(f1),
        "accuracy": float(acc),
        "confusion": cm,
        "time_sec": float(elapsed),
        "note": "Trained without CrossValidator due to laptop RAM constraints; CV demonstrated on linear models."
    }

    with open(OUT_METRICS, "a") as f:
        f.write(json.dumps(record) + "\n")

    print("[RESULT]", record)

rf = RandomForestClassifier(
    featuresCol="features", labelCol="label",
    numTrees=30, maxDepth=8, maxBins=32,
    subsamplingRate=0.7, featureSubsetStrategy="sqrt",
    seed=42
)

gbt = GBTClassifier(
    featuresCol="features", labelCol="label",
    maxIter=20, maxDepth=3, stepSize=0.1,
    seed=42
)

fit_eval_no_cv("RandomForest_fast", rf)
fit_eval_no_cv("GBT_fast", gbt)

train.unpersist()
test.unpersist()
spark.stop()

print(f"\n[DONE] Tree model metrics appended to {OUT_METRICS}")
