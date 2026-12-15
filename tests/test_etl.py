"""ETL correctness + leakage guard on a tiny synthetic game (runs Spark locally)."""
import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")
from pyspark.sql import SparkSession  # noqa: E402

from pitchgnn.etl_spark import RAW_COLUMNS, transform  # noqa: E402

# Columns measured on the CURRENT pitch: must never be features.
POST_PITCH = {"pitch_type", "release_speed", "plate_x", "plate_z", "description", "outcome",
              "pfx_x", "pfx_z", "release_spin_rate", "launch_speed", "launch_angle", "events",
              "estimated_ba_using_speedangle", "woba_value", "zone", "type", "bb_type"}


@pytest.fixture(scope="module")
def spark():
    s = SparkSession.builder.master("local[1]").appName("test").getOrCreate()
    yield s
    s.stop()


def _pitch(ab, num, pt, pitcher=1, speed=95.0, desc="ball", balls=0, strikes=0, game_type="R"):
    return dict(game_pk=10, game_date="2023-05-01", game_type=game_type, pitcher=pitcher, batter=100 + ab,
                at_bat_number=ab, pitch_number=num, pitch_type=pt, release_speed=speed, plate_x=0.1,
                plate_z=2.4, description=desc, balls=balls, strikes=strikes, outs_when_up=0, inning=1,
                inning_topbot="Top", on_1b=None, on_2b=None, on_3b=None, bat_score=0, fld_score=1,
                stand="R", p_throws="R")


SCHEMA = ("game_pk long, game_date string, game_type string, pitcher long, batter long, at_bat_number int, "
          "pitch_number int, pitch_type string, release_speed double, plate_x double, plate_z double, "
          "description string, balls int, strikes int, outs_when_up int, inning int, inning_topbot string, "
          "on_1b long, on_2b long, on_3b long, bat_score int, fld_score int, stand string, p_throws string")


def _run(spark, rows):
    sdf = spark.createDataFrame([tuple(r[c] for c in RAW_COLUMNS) for r in rows], SCHEMA)
    return transform(sdf).toPandas().sort_values(["pitcher", "at_bat_number", "pitch_number"]).reset_index(drop=True)


def test_no_current_pitch_measurements_survive(spark):
    out = _run(spark, [_pitch(1, 1, "FF")])
    assert not (set(out.columns) & POST_PITCH)


def test_lags_follow_pitcher_order_and_skip_other_pitchers(spark):
    rows = [_pitch(1, 1, "FF", speed=96.0), _pitch(1, 2, "SL", speed=85.0, desc="swinging_strike"),
            _pitch(2, 1, "PO"),  # pitchout: unlabeled, dropped, but still counts as history
            _pitch(2, 2, "CH", desc="foul"),
            _pitch(3, 1, "CU", pitcher=2)]  # different pitcher: no history
    out = _run(spark, rows)
    assert out["label"].tolist() == ["FF", "SL", "CH", "CU"]  # PO dropped as a target
    first, second, ch, reliever = (out.iloc[i] for i in range(4))
    assert pd.isna(first["prev1_outcome"])
    assert second["prev1_label"] == "FF" and second["prev1_speed"] == 96 and second["prev1_same_ab"] == 1
    assert pd.isna(ch["prev1_label"]) and ch["prev1_outcome"] == "ball"  # the pitchout
    assert ch["prev2_label"] == "SL" and ch["prev2_outcome"] == "swinging_strike" and ch["prev2_same_ab"] == 0
    assert pd.isna(reliever["prev1_outcome"])


def test_season_to_date_counts_use_only_earlier_games(spark):
    g1 = [_pitch(1, 1, "FF"), _pitch(1, 2, "SL", strikes=2)]
    g2 = [dict(_pitch(1, 1, "CH"), game_pk=11, game_date="2023-05-06"),
          dict(_pitch(1, 2, "CH"), game_pk=11, game_date="2023-05-06")]
    out = _run(spark, g1 + g2).sort_values(["game_pk", "pitch_number"])
    first_game, second_game = out[out.game_pk == 10], out[out.game_pk == 11]
    assert (first_game[["std_FF", "std_SL", "std_CH"]].to_numpy() == 0).all()
    assert (second_game["std_FF"] == 1).all() and (second_game["std_SL"] == 1).all()
    assert (second_game["std_CH"] == 0).all()  # current game's own pitches never count
    assert (second_game["std2k_SL"] == 1).all() and (second_game["std2k_FF"] == 0).all()


def test_drops_non_regular_season(spark):
    out = _run(spark, [_pitch(1, 1, "FF", game_type="S"), _pitch(1, 2, "FF")])
    assert len(out) == 1
