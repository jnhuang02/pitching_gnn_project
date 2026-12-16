"""Serving featurization must match training featurization exactly."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pitchgnn.config import SERVING_GRAPH_YEAR

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "serving" / "model" / "pitch_model.onnx"
DATA = ROOT / "data" / "processed" / "pitches"
pytestmark = pytest.mark.skipif(not (MODEL.exists() and DATA.exists()),
                                reason="needs exported model and processed data")


@pytest.fixture(scope="module")
def rows():
    df = pd.read_parquet(DATA, filters=[("year", "=", SERVING_GRAPH_YEAR)])
    return df.sample(500, random_state=1).reset_index(drop=True)


def test_request_featurization_matches_training(rows):
    from bench import row_to_request
    from lambda_handler import request_to_columns
    from pitchgnn.features import context_features, sequence_features

    want_ctx = context_features(rows)
    want_seq = sequence_features(rows)
    for i, r in rows.iterrows():
        cols = request_to_columns(row_to_request(r.to_dict()))
        np.testing.assert_allclose(context_features(cols)[0], want_ctx[i], atol=1e-6)
        for got, want in zip(sequence_features(cols), want_seq):
            np.testing.assert_allclose(got[0], want[i], atol=1e-5)


def test_handler_response(rows):
    from bench import row_to_request
    from lambda_handler import handler

    resp = handler({"body": json.dumps(row_to_request(rows.iloc[0].to_dict()))}, None)
    assert resp["statusCode"] == 200
    body = json.loads(resp["body"])
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    assert body["prediction"] in body["probabilities"]


def test_handler_rejects_bad_request():
    from lambda_handler import handler
    resp = handler({"body": json.dumps({"pitcher_id": 1, "batter_id": 2, "state": {"balls": 0}})}, None)
    assert resp["statusCode"] == 400
