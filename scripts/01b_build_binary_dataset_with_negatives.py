import os, time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel

RAW_DIR = "data/raw"
OUT_DIR = "data/parquet/msmarco_binary_with_negs"

NEG_PER_POS = int(os.environ.get("NEG_PER_POS", "2"))      
SAMPLE_FRACTION = float(os.environ.get("SAMPLE_FRACTION", "0.05")) 

spark = (
    SparkSession.builder
    .appName("MSMARCO_Binary_With_Negatives")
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
qrels_dev_path   = os.path.join(RAW_DIR, "qrels.dev.tsv")
qt = os.path.join(RAW_DIR, "queries.train.tsv")
qd = os.path.join(RAW_DIR, "queries.dev.tsv")

def read_queries(path: str):
    return (spark.read.option("sep","\t").csv(path)
            .toDF("qid","query")
            .withColumn("qid", F.col("qid").cast("long")))

queries = read_queries(qt).unionByName(read_queries(qd)).dropDuplicates(["qid"])
queries = queries.persist(StorageLevel.MEMORY_AND_DISK)

collection = (spark.read.option("sep","\t").csv(collection_path)
              .toDF("pid","passage")
              .withColumn("pid", F.col("pid").cast("long")))


def read_qrels(path: str, split: str):
    return (spark.read.option("sep","\t").csv(path)
            .toDF("qid","unused","pid","rel")
            .select(F.col("qid").cast("long").alias("qid"),
                    F.col("pid").cast("long").alias("pid"))
            .withColumn("label", F.lit(1))
            .withColumn("split", F.lit(split)))

pos_train = read_qrels(qrels_train_path, "train")
pos_dev   = read_qrels(qrels_dev_path, "dev")
pos = pos_train.unionByName(pos_dev)


if SAMPLE_FRACTION < 1.0:
    pos = pos.sample(False, SAMPLE_FRACTION, seed=42)

pos = pos.persist(StorageLevel.MEMORY_AND_DISK)
print("[INFO] Positives sampled:", pos.count())


pid_pool = collection.select("pid").sample(False, 0.002, seed=7) 
pid_pool = pid_pool.persist(StorageLevel.MEMORY_AND_DISK)
print("[INFO] PID pool size:", pid_pool.count())


negs = (
    pos.select("qid","split")
       .withColumn("k", F.explode(F.array([F.lit(i) for i in range(NEG_PER_POS)])))
       .drop("k")
       .join(pid_pool.withColumnRenamed("pid","neg_pid"), how="cross")
)


target_negs = pos.count() * NEG_PER_POS
negs = negs.orderBy(F.rand(seed=99)).limit(target_negs)

negs = negs.select(F.col("qid"),
                   F.col("neg_pid").alias("pid"),
                   F.lit(0).alias("label"),
                   F.col("split"))


pos_key = pos.select("qid","pid").withColumn("is_pos", F.lit(1))
negs = (negs.join(pos_key, on=["qid","pid"], how="left")
            .filter(F.col("is_pos").isNull())
            .drop("is_pos"))

print("[INFO] Negatives created:", negs.count())

pairs = pos.select("qid","pid","label","split").unionByName(negs)


dataset = (
    pairs.join(F.broadcast(queries), on="qid", how="inner")
         .join(collection, on="pid", how="inner")
         .select("qid","pid","query","passage","label","split")
)

print("[INFO] Final dataset rows:", dataset.count())
dataset.groupBy("split","label").count().orderBy("split","label").show(50, False)


(dataset.repartition(16,"split","label")
        .write.mode("overwrite")
        .partitionBy("split","label")
        .option("compression","snappy")
        .parquet(OUT_DIR))

print(f"[DONE] Parquet written to: {OUT_DIR}")
print(f"[TIME] {time.time()-t0:.1f} seconds")

pos.unpersist()
pid_pool.unpersist()
queries.unpersist()
spark.stop()
