import numpy as np
import pandas as pd
import pytest
import torch

from pitchgnn.classify.features import fingerprints, knn_edges, pitch_features
from pitchgnn.classify.models import PitchNet, PitchNetGNN
from pitchgnn.config import NUM_CLASSES

pyspark = pytest.importorskip("pyspark")


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession
    s = SparkSession.builder.master("local[1]").appName("test-classify").getOrCreate()
    yield s
    s.stop()


SCHEMA = ("game_pk long, game_date string, game_type string, pitcher long, at_bat_number int, pitch_number int, "
          "p_throws string, pitch_type string, release_speed double, release_spin_rate double, spin_axis double, "
          "pfx_x double, pfx_z double, release_pos_x double, release_pos_z double, release_extension double")


def _row(n, speed, throws="R", pfx_x=0.5, axis=200.0, pt="FF"):
    return (1, "2023-05-01", "R", 7, n, 1, throws, pt, speed, 2300.0, axis, pfx_x, 1.2, -2.0, 6.0, 6.5)


def test_etl_mirrors_lefties_and_rolls_causally(spark):
    from pitchgnn.classify.etl import transform
    rows = [_row(1, 95.0, "L", 0.5, 200.0), _row(2, 85.0, "L", 0.5, 200.0), _row(3, 90.0, "L", 0.5, 200.0)]
    out = transform(spark.createDataFrame(rows, SCHEMA)).toPandas().sort_values("at_bat_number")
    assert (out["pfx_x"] == -0.5).all() and (out["release_pos_x"] == 2.0).all() and (out["spin_axis"] == 160).all()
    assert out["roll_n"].tolist() == [0, 1, 2]
    third = out.iloc[2]  # stats from the two earlier pitches only, not its own 90 mph
    assert third["roll_min_release_speed"] == 85.0 and third["roll_max_release_speed"] == 95.0


def _df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"pitcher": rng.integers(1, 30, n), "release_speed": rng.normal(89, 5, n),
                      "release_spin_rate": rng.normal(2300, 200, n), "spin_axis": rng.uniform(0, 360, n),
                      "pfx_x": rng.normal(0, 0.8, n), "pfx_z": rng.normal(0.8, 0.6, n),
                      "release_pos_x": rng.normal(-2, 0.3, n), "release_pos_z": rng.normal(6, 0.3, n),
                      "release_extension": rng.normal(6.4, 0.3, n), "roll_n": rng.integers(0, 300, n)})
    for c in ["release_speed", "release_spin_rate", "pfx_x", "pfx_z"]:
        d[f"roll_min_{c}"], d[f"roll_max_{c}"] = d[c] - 3, d[c] + 3
        d[f"roll_mean_{c}"], d[f"roll_std_{c}"] = d[c], 1.0
    return d


def test_features_fingerprints_graph():
    d = _df()
    x, stats = pitch_features(d)
    assert np.isfinite(x).all()
    low = d["roll_n"].to_numpy() < 10
    assert (x[low, 9:17] == 0).all()  # pitcher-relative features zeroed without history
    ids, fp = fingerprints(d)
    assert len(ids) == d["pitcher"].nunique() and np.isfinite(fp).all()
    e = knn_edges((fp - fp.mean(0)) / (fp.std(0) + 1e-2), k=5)
    assert (e[0] != e[1]).all()  # no self loops
    assert set(map(tuple, e.T)) == set(map(tuple, e[::-1].T))  # symmetric


def test_models_forward():
    x = torch.randn(16, 20)
    pn = PitchNet(10, 20)
    assert pn(x, torch.randint(0, 10, (16,))).shape == (16, NUM_CLASSES)
    g = {"fp": torch.randn(10, 8), "node_id": torch.arange(10), "edge_index": torch.randint(0, 10, (2, 40))}
    gnn = PitchNetGNN(10, 8, 20)
    assert gnn(x, torch.randint(0, 10, (16,)), g).shape == (16, NUM_CLASSES)
