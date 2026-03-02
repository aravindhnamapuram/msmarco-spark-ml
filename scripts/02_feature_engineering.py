import os
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, HashingTF, IDF

IN_DIR  = "data/parquet/msmarco_binary_with_negs"
OUT_DIR = "data/parquet/msmarco_features_tfidf_binary"

spark = (
    SparkSession.builder
    .appName("MSMARCO_Feature_Engineering")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .config("spark.executor.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

t0 = time.time()

df = spark.read.parquet(IN_DIR)


df = df.withColumn(
    "text",
    F.concat_ws(" ", F.coalesce(F.col("query"), F.lit("")), F.coalesce(F.col("passage"), F.lit("")))
).select("qid", "pid", "split", "label", "text")

print("[INFO] Loaded rows:", df.count())
print("[INFO] Label distribution:")
df.groupBy("split", "label").count().orderBy("split", "label").show(20, False)

tokenizer = RegexTokenizer(inputCol="text", outputCol="tokens", pattern="\\W+")
stop_rm  = StopWordsRemover(inputCol="tokens", outputCol="tokens_clean")

tf = HashingTF(inputCol="tokens_clean", outputCol="tf", numFeatures=1<<18) 
idf = IDF(inputCol="tf", outputCol="features")

pipeline = Pipeline(stages=[tokenizer, stop_rm, tf, idf])


train_df = df.filter(F.col("split") == "train")
dev_df   = df.filter(F.col("split") == "dev")

model = pipeline.fit(train_df)

train_fe = model.transform(train_df).select("qid","pid","split","label","features")
dev_fe   = model.transform(dev_df).select("qid","pid","split","label","features")

out = train_fe.unionByName(dev_fe)


(
    out.repartition(16, "split", "label")
       .write.mode("overwrite")
       .partitionBy("split", "label")
       .parquet(OUT_DIR)
)

print(f"[DONE] Features written to: {OUT_DIR}")
print(f"[TIME] {time.time() - t0:.1f} seconds")

spark.stop()
