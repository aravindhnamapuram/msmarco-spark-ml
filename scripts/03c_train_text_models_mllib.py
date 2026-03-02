import os, time, json
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel

from pyspark.ml.classification import LogisticRegression, LinearSVC, NaiveBayes
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

IN_DIR = "data/parquet/msmarco_features_tfidf_binary"
OUT_METRICS = "results/metrics/mllib_metrics.jsonl"
OUT_PRED_DIR = "results/preds"

spark = (
    SparkSession.builder
    .appName("MSMARCO_Text_Models")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .config("spark.executor.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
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

train = train.persist(StorageLevel.MEMORY_AND_DISK)
test  = test.persist(StorageLevel.MEMORY_AND_DISK)

print("[INFO] Train rows:", train.count())
print("[INFO] Test rows :", test.count())
train.groupBy("label").count().show()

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

def save_metrics(model_name, pred, elapsed, note="", grid_size=None, cv_avg=None):
    auc = evaluator_auc.evaluate(pred)
    pr  = evaluator_pr.evaluate(pred)
    f1  = evaluator_f1.evaluate(pred)
    acc = evaluator_acc.evaluate(pred)
    cm  = confusion_counts(pred)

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
        "note": note
    }
    if grid_size is not None:
        record["param_grid_size"] = int(grid_size)
    if cv_avg is not None:
        record["cv_avg_auc"] = [float(x) for x in cv_avg]

    with open(OUT_METRICS, "a") as f:
        f.write(json.dumps(record) + "\n")

    print("[RESULT]", record)

def fit_eval_cv(model_name, estimator, grid_params):
    print(f"\n[MODEL] {model_name} (CV)")
    start = time.time()

    grid = ParamGridBuilder()
    for p, values in grid_params.items():
        grid = grid.addGrid(p, values)
    grid = grid.build()

    cv = CrossValidator(
        estimator=estimator,
        estimatorParamMaps=grid,
        evaluator=evaluator_auc,
        numFolds=2,       
        parallelism=1,   
        seed=42
    )
    cv_model = cv.fit(train)
    best = cv_model.bestModel
    pred = best.transform(test)

    save_metrics(model_name, pred, time.time()-start,
                 note="CrossValidator used with computationally constrained grid (8GB laptop).",
                 grid_size=len(grid), cv_avg=cv_model.avgMetrics)

def fit_eval_no_cv(model_name, estimator):
    print(f"\n[MODEL] {model_name} (no CV)")
    start = time.time()
    model = estimator.fit(train)
    pred = model.transform(test)
    save_metrics(model_name, pred, time.time()-start,
                 note="No CV due to computational constraints; model chosen as text-friendly baseline.")


lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=50)
lr_params = { lr.regParam: [0.0, 0.01], lr.elasticNetParam: [0.0, 1.0] }


svm = LinearSVC(featuresCol="features", labelCol="label", maxIter=50)
svm_params = { svm.regParam: [0.01, 0.1] }


nb = NaiveBayes(featuresCol="features", labelCol="label", modelType="multinomial", smoothing=1.0)

fit_eval_cv("LogReg_CV", lr, lr_params)
fit_eval_cv("LinearSVM_CV", svm, svm_params)
fit_eval_no_cv("NaiveBayes", nb)


try:
    from pyspark.ml.classification import FMClassifier
    fm = FMClassifier(featuresCol="features", labelCol="label", stepSize=0.1, factorSize=8, maxIter=20, regParam=0.01, seed=42)
    fit_eval_no_cv("FMClassifier", fm)
except Exception as e:
    print("[INFO] FMClassifier not available in this Spark build; skipping.")

train.unpersist()
test.unpersist()
spark.stop()

print(f"\n[DONE] Metrics appended to {OUT_METRICS}")
