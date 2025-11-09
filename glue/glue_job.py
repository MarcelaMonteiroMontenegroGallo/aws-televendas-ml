import sys
from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType

args = getResolvedOptions(sys.argv, [
    'JOB_NAME',
    'SOURCE_S3',        # ex: s3://meu-bucket/raw/telemarketing.csv
    'TARGET_S3'         # ex: s3://meu-bucket/prepared/televendas/
])

sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
job = Job(glueContext)
job.init(args['JOB_NAME'], args)

# 1) Ler CSV
df = spark.read.option("header", True).option("inferSchema", True).csv(args['SOURCE_S3'])

feature_cols = ["tempo_ligacao_seg","qtd_ligacoes_mes","renda_aprox","score_lead","idade"]
label_col = "converteu"

# Tipagem
for c in feature_cols:
    df = df.withColumn(c, F.col(c).cast(DoubleType()))
df = df.withColumn(label_col, F.col(label_col).cast(IntegerType()))

df = df.dropna(subset=feature_cols + [label_col])

# Normalização min-max
stats = df.select(
    *[F.min(c).alias(f"{c}_min") for c in feature_cols],
    *[F.max(c).alias(f"{c}_max") for c in feature_cols],
).collect()[0].asDict()

def minmax(col):
    return (F.col(col) - F.lit(stats[f"{col}_min"])) / (
        F.lit(stats[f"{col}_max"]) - F.lit(stats[f"{col}_min"]) + F.lit(1e-9)
    )

for c in feature_cols:
    df = df.withColumn(c, minmax(c))

df = df.orderBy(F.rand())
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

(train_df.coalesce(1)
 .write.mode("overwrite").option("header", True)
 .csv(args['TARGET_S3'] + "train/"))

(test_df.coalesce(1)
 .write.mode("overwrite").option("header", True)
 .csv(args['TARGET_S3'] + "test/"))

job.commit()
