import os
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel

RAW_DIR = "data/raw"
OUT_DIR = "data/parquet/msmarco_passage_relevance"


spark = (
    SparkSession.builder
    .appName("MSMARCO_Ingest_Parquet")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .config("spark.executor.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

t0 = time.time()


collection_path = os.path.join(RAW_DIR, "collection.tsv")
qrels_train_path = os.path.join(RAW_DIR, "qrels.train.tsv")
qrels_dev_path = os.path.join(RAW_DIR, "qrels.dev.tsv")


train_q = os.path.join(RAW_DIR, "queries.train.tsv")
dev_q   = os.path.join(RAW_DIR, "queries.dev.tsv")

if os.path.exists(train_q) and os.path.exists(dev_q):
    queries_path = None 
    print("[INFO] Using queries files: queries.train.tsv + queries.dev.tsv")
elif os.path.exists(train_q):
    queries_path = train_q
    print("[INFO] Using queries file: queries.train.tsv")
elif os.path.exists(dev_q):
    queries_path = dev_q
    print("[INFO] Using queries file: queries.dev.tsv")
else:
    raise FileNotFoundError("Missing queries.train.tsv/queries.dev.tsv in data/raw. Re-extract queries.tar.gz.")

collection = (
    spark.read.option("sep", "\t")
    .option("inferSchema", "false")
    .csv(collection_path)
    .toDF("pid", "passage")
    .withColumn("pid", F.col("pid").cast("long"))
)

bad_pid = collection.filter(F.col("pid").isNull()).count()
if bad_pid > 0:
    print(f"[WARN] Found {bad_pid} rows with null pid in collection")


def read_queries(path: str):
    return (
        spark.read.option("sep", "	")
        .option("inferSchema", "false")
        .csv(path)
        .toDF("qid", "query")
        .withColumn("qid", F.col("qid").cast("long"))
    )

if queries_path is None:
    queries = read_queries(os.path.join(RAW_DIR, "queries.train.tsv")).unionByName(
        read_queries(os.path.join(RAW_DIR, "queries.dev.tsv"))
    ).dropDuplicates(["qid"])
else:
    queries = read_queries(queries_path)



def read_qrels(path: str):
    return (
        spark.read.option("sep", "\t").csv(path)
        .toDF("qid", "unused", "pid", "label")
        .select(
            F.col("qid").cast("long").alias("qid"),
            F.col("pid").cast("long").alias("pid"),
            F.col("label").cast("int").alias("label"),
        )
        .withColumn("label", F.when(F.col("label") > 0, F.lit(1)).otherwise(F.lit(0)))
    )

qrels_train = read_qrels(qrels_train_path).withColumn("split", F.lit("train"))
qrels_dev   = read_qrels(qrels_dev_path).withColumn("split", F.lit("dev"))

qrels = qrels_train.unionByName(qrels_dev)


qrels = qrels.persist(StorageLevel.MEMORY_AND_DISK)

print("[INFO] Counts:")
print("  collection:", collection.count())
print("  queries   :", queries.count())
print("  qrels     :", qrels.count())


dataset = (
    qrels.join(F.broadcast(queries), on="qid", how="inner")
         .join(collection, on="pid", how="inner")
         .select("qid", "pid", "query", "passage", "label", "split")
)

dataset = dataset.persist(StorageLevel.MEMORY_AND_DISK)

print("[INFO] dataset rows after joins:", dataset.count())


SAMPLE_FRACTION = float(os.environ.get("SAMPLE_FRACTION", "1.0"))
if SAMPLE_FRACTION < 1.0:
    dataset_to_write = dataset.sample(withReplacement=False, fraction=SAMPLE_FRACTION, seed=42)
    print(f"[INFO] Writing sampled dataset fraction={SAMPLE_FRACTION}")
else:
    dataset_to_write = dataset
    print("[INFO] Writing FULL dataset")


(
    dataset_to_write
    .repartition(32, "split", "label")  
    .write.mode("overwrite")
    .partitionBy("split", "label")
    .option("compression", "snappy")
    .parquet(OUT_DIR)
)

print(f"[DONE] Parquet written to: {OUT_DIR}")
print(f"[TIME] {time.time() - t0:.1f} seconds")

qrels.unpersist()
dataset.unpersist()
spark.stop()
