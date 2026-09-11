from dataclasses import asdict

import pandas as pd

from stock_lab.audit import build_run_audit, stable_fingerprint
from stock_lab.models import RunConfig


def frame(values):
    index = pd.bdate_range("2026-01-01", periods=len(values))
    return pd.DataFrame({"Close": values, "Volume": [1_000_000] * len(values)}, index=index)


def test_stable_fingerprint_ignores_mapping_order():
    left = {"symbols": ["MSFT", "ANET"], "caps": {"max": 75, "budget": 150}}
    right = {"caps": {"budget": 150, "max": 75}, "symbols": ["MSFT", "ANET"]}

    assert stable_fingerprint(left) == stable_fingerprint(right)


def test_run_audit_has_deterministic_fingerprints_without_created_at():
    histories = {"MSFT": frame([100, 101, 102]), "ANET": frame([50, 49, 51])}
    config_a = RunConfig(universe=["MSFT", "ANET"], created_at="2026-08-20T01:00:00+00:00")
    config_b = RunConfig(universe=["MSFT", "ANET"], created_at="2026-08-20T02:00:00+00:00")

    audit_a = build_run_audit(histories, engine="stock", allocation_model="hrp", config=asdict(config_a))
    audit_b = build_run_audit(histories, engine="stock", allocation_model="hrp", config=asdict(config_b))

    assert len(audit_a["run_fingerprint"]) == 16
    assert audit_a["config_fingerprint"] == audit_b["config_fingerprint"]
    assert audit_a["data_fingerprint"] == audit_b["data_fingerprint"]
    assert audit_a["run_fingerprint"] == audit_b["run_fingerprint"]


def test_run_audit_fingerprint_changes_when_data_changes():
    config = asdict(RunConfig(universe=["MSFT"]))
    audit_a = build_run_audit({"MSFT": frame([100, 101, 102])}, "stock", "score_bucket", config=config)
    audit_b = build_run_audit({"MSFT": frame([100, 101, 103])}, "stock", "score_bucket", config=config)

    assert audit_a["data_fingerprint"] != audit_b["data_fingerprint"]
    assert audit_a["run_fingerprint"] != audit_b["run_fingerprint"]
