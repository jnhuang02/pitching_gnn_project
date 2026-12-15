"""PySpark ETL for pitch CLASSIFICATION (labeling a pitch from its tracking data).

Unlike the next-pitch predictor, here the pitch's own tracking measurements are
the inputs, following MLB's pitch classification write-up (Schwartz & Sharpe,
MLB Technology Blog, 2020):
  * velocity, spin rate, spin axis, horizontal/vertical break, release point
    (+ extension)
  * handedness normalization: lefties are mirrored so all pitchers look right-handed
  * pitcher-relative scaling from ROLLING metrics: each pitch is compared with
    the same pitcher's previous ROLL_N pitches (min/max/mean/std), so a 90 mph
    changeup from a 100 mph pitcher is recognisably "slow for him". Only
    earlier pitches are used, and no labels are used.

Usage:
  python -m pitchgnn.classify.etl --input data/raw/statcast_2021.csv ... --output data/processed/classify
"""
import argparse

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

try:
    from pitchgnn.config import PITCH_TYPE_MAP
except ImportError:  # pragma: no cover  (flat file on EMR)
    from config import PITCH_TYPE_MAP

ROLL_N = 300
TRACKING = ["release_speed", "release_spin_rate", "spin_axis", "pfx_x", "pfx_z",
            "release_pos_x", "release_pos_z", "release_extension"]
SCALED = ["release_speed", "release_spin_rate", "pfx_x", "pfx_z"]  # pitcher-relative versions
RAW_COLUMNS = ["game_pk", "game_date", "game_type", "pitcher", "at_bat_number", "pitch_number",
               "p_throws", "pitch_type", *TRACKING]


def transform(df):
    m = F.create_map([F.lit(x) for kv in PITCH_TYPE_MAP.items() for x in kv])
    lefty = F.col("p_throws") == "L"
    df = (df.select(*RAW_COLUMNS).where(F.col("game_type") == "R")
          .withColumn("label", m[F.col("pitch_type")])
          .withColumn("game_date", F.to_date("game_date"))
          .withColumn("year", F.year("game_date"))
          .dropna(subset=TRACKING)
          # mirror lefties: glove/arm side become the same for everyone
          .withColumn("pfx_x", F.when(lefty, -F.col("pfx_x")).otherwise(F.col("pfx_x")))
          .withColumn("release_pos_x", F.when(lefty, -F.col("release_pos_x")).otherwise(F.col("release_pos_x")))
          .withColumn("spin_axis", F.when(lefty, 360 - F.col("spin_axis")).otherwise(F.col("spin_axis"))))

    # Rolling pitcher-relative stats over the previous ROLL_N tracked pitches
    # (across seasons, all pitches incl. unlabeled ones; strictly before this one).
    w = (Window.partitionBy("pitcher").orderBy("game_date", "game_pk", "at_bat_number", "pitch_number")
         .rowsBetween(-ROLL_N, -1))
    df = df.withColumn("roll_n", F.count(F.lit(1)).over(w))
    for c in SCALED:
        df = (df.withColumn(f"roll_min_{c}", F.min(c).over(w))
              .withColumn(f"roll_max_{c}", F.max(c).over(w))
              .withColumn(f"roll_mean_{c}", F.avg(c).over(w))
              .withColumn(f"roll_std_{c}", F.stddev(c).over(w)))
    return df.where(F.col("label").isNotNull()).drop("pitch_type", "game_type")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, nargs="+")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    spark = SparkSession.builder.appName("pitchgnn-classify-etl").getOrCreate()
    raw = None
    for path in args.input:  # union by name: Savant's column layout changes across seasons
        part = spark.read.csv(path, header=True, inferSchema=True).select(*RAW_COLUMNS)
        raw = part if raw is None else raw.unionByName(part)
    transform(raw).repartition("year").write.mode("overwrite").partitionBy("year").parquet(args.output)
    print(f"wrote {spark.read.parquet(args.output).count():,} pitches -> {args.output}")
    spark.stop()


if __name__ == "__main__":
    main()
