"""PySpark ETL: raw Statcast CSVs -> model-ready pitch table (parquet).

Each output row is one regular-season pitch with
  * label: the pitch's class (``label``)
  * pre-pitch game state (count, outs, inning, runners, score, handedness)
  * the pitcher's previous SEQ_LEN pitches in the same game (class, velocity,
    location, outcome). These are all observed *before* the current pitch.

Nothing measured on the current pitch (velocity, movement, location, contact)
is kept as a feature; ``tests/test_leakage.py`` enforces that.

Runs unchanged locally or on EMR:
  local: python -m pitchgnn.etl_spark --input data/raw/statcast_*.csv --output data/processed/pitches
  EMR:   spark-submit --py-files config.py etl_spark.py \
           --input s3://BUCKET/raw/statcast_2021.csv s3://BUCKET/raw/statcast_2022.csv ... \
           --output s3://BUCKET/processed/pitches

Each season file is read separately and unioned *by column name*: Savant adds
columns over the years, so a single multi-file CSV read (which applies the
first file's header positionally) would silently misalign columns.
"""
import argparse

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

try:  # package import locally, flat file when shipped to EMR with --py-files
    from pitchgnn.config import DESCRIPTION_MAP, PITCH_CLASSES, PITCH_TYPE_MAP, SEQ_LEN
except ImportError:  # pragma: no cover
    from config import DESCRIPTION_MAP, PITCH_CLASSES, PITCH_TYPE_MAP, SEQ_LEN

RAW_COLUMNS = [
    "game_pk", "game_date", "game_type", "pitcher", "batter", "at_bat_number", "pitch_number",
    "pitch_type", "release_speed", "plate_x", "plate_z", "description",
    "balls", "strikes", "outs_when_up", "inning", "inning_topbot",
    "on_1b", "on_2b", "on_3b", "bat_score", "fld_score", "stand", "p_throws",
]


def _map_col(col, mapping, default=None):
    expr = F.create_map([F.lit(x) for kv in mapping.items() for x in kv])
    out = expr[col]
    return F.coalesce(out, F.lit(default)) if default is not None else out


def transform(df):
    df = df.select(*RAW_COLUMNS).where(F.col("game_type") == "R")

    df = (df
          .withColumn("label", _map_col(F.col("pitch_type"), PITCH_TYPE_MAP))
          .withColumn("outcome", _map_col(F.col("description"), DESCRIPTION_MAP, "other"))
          .withColumn("game_date", F.to_date("game_date"))
          .withColumn("year", F.year("game_date")))

    # Order of pitches thrown by a pitcher within a game.
    w = Window.partitionBy("game_pk", "pitcher").orderBy("at_bat_number", "pitch_number")
    df = df.withColumn("pitcher_game_pitch_idx", F.row_number().over(w) - 1)

    # Lag features: previous pitches by this pitcher in this game. Computed
    # BEFORE dropping unlabeled rows so that e.g. a pitchout still counts as
    # "previous pitch" context; its class is simply null.
    for k in range(1, SEQ_LEN + 1):
        df = (df
              .withColumn(f"prev{k}_label", F.lag("label", k).over(w))
              .withColumn(f"prev{k}_speed", F.lag("release_speed", k).over(w))
              .withColumn(f"prev{k}_plate_x", F.lag("plate_x", k).over(w))
              .withColumn(f"prev{k}_plate_z", F.lag("plate_z", k).over(w))
              .withColumn(f"prev{k}_outcome", F.lag("outcome", k).over(w))
              .withColumn(f"prev{k}_same_ab",
                          (F.lag("at_bat_number", k).over(w) == F.col("at_bat_number")).cast("int")))

    df = df.where(F.col("label").isNotNull())

    # Season-to-date pitch counts per class for the pitcher, from games strictly
    # BEFORE the current one (overall and in 2-strike counts).
    per_game = df.groupBy("pitcher", "year", "game_date", "game_pk").agg(
        *[F.sum((F.col("label") == c).cast("int")).alias(f"std_{c}") for c in PITCH_CLASSES],
        *[F.sum(((F.col("label") == c) & (F.col("strikes") == 2)).cast("int")).alias(f"std2k_{c}")
          for c in PITCH_CLASSES])
    w_season = (Window.partitionBy("pitcher", "year").orderBy("game_date", "game_pk")
                .rowsBetween(Window.unboundedPreceding, -1))
    std_cols = [f"std_{c}" for c in PITCH_CLASSES] + [f"std2k_{c}" for c in PITCH_CLASSES]
    per_game = per_game.select("pitcher", "game_pk",
                               *[F.coalesce(F.sum(c).over(w_season), F.lit(0)).alias(c) for c in std_cols])
    df = df.join(per_game, ["pitcher", "game_pk"], "left")

    df = (df
          .withColumn("on_1b", F.col("on_1b").isNotNull().cast("int"))
          .withColumn("on_2b", F.col("on_2b").isNotNull().cast("int"))
          .withColumn("on_3b", F.col("on_3b").isNotNull().cast("int"))
          .withColumn("score_diff", F.col("bat_score") - F.col("fld_score"))
          .withColumn("is_top", (F.col("inning_topbot") == "Top").cast("int"))
          # Current-pitch measurements are dropped: they are only known after release.
          .drop("pitch_type", "release_speed", "plate_x", "plate_z", "description", "outcome",
                "game_type", "bat_score", "fld_score", "inning_topbot"))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, nargs="+", help="season CSVs (local or s3://)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    spark = (SparkSession.builder.appName("pitchgnn-etl")
             .config("spark.sql.session.timeZone", "UTC")
             .getOrCreate())
    raw = None
    for path in args.input:
        part = spark.read.csv(path, header=True, inferSchema=True).select(*RAW_COLUMNS)
        raw = part if raw is None else raw.unionByName(part)
    out = transform(raw)
    out.repartition("year").write.mode("overwrite").partitionBy("year").parquet(args.output)
    n = spark.read.parquet(args.output).count()
    print(f"wrote {n:,} pitches -> {args.output}")
    spark.stop()


if __name__ == "__main__":
    main()
