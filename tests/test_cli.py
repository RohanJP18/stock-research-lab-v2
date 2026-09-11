import json
import sys

from stock_lab import cli


def test_cli_accepts_catalyst_feed_for_stock_run(tmp_path, monkeypatch):
    catalyst_path = tmp_path / "catalysts.json"
    output_path = tmp_path / "stock_run.json"
    catalyst_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "ALPHA",
                    "event_type": "earnings",
                    "guidance_revision": "positive",
                    "sector_strength": "strong",
                    "catalyst_age_days": 1,
                    "source_confidence": "high",
                    "source_title": "Alpha structured event",
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stock-lab",
            "--synthetic",
            "--symbols",
            "ALPHA,BETA",
            "--catalyst-feed",
            str(catalyst_path),
            "--output",
            str(output_path),
        ],
    )

    assert cli.main() == 0

    data = json.loads(output_path.read_text(encoding="utf-8"))
    alpha = next(candidate for candidate in data["candidates"] if candidate["symbol"] == "ALPHA")
    assert alpha["catalyst_record"]["event_type"] == "earnings"
    assert alpha["catalyst_record"]["source_title"] == "Alpha structured event"
    assert data["audit"]["catalyst_feed_symbols"] == ["ALPHA"]
    assert "Catalyst Evidence" in output_path.with_suffix(".md").read_text(encoding="utf-8")


def test_cli_accepts_catalyst_feed_for_leveraged_run(tmp_path, monkeypatch):
    catalyst_path = tmp_path / "catalysts.json"
    output_path = tmp_path / "leveraged_run.json"
    catalyst_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "TQQQ",
                    "event_type": "macro",
                    "guidance_revision": "positive",
                    "sector_strength": "strong",
                    "catalyst_age_days": 1,
                    "source_confidence": "high",
                    "source_title": "Risk-on macro event",
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stock-lab",
            "--synthetic",
            "--leveraged",
            "--symbols",
            "TQQQ",
            "--lookback-days",
            "90",
            "--catalyst-feed",
            str(catalyst_path),
            "--output",
            str(output_path),
        ],
    )

    assert cli.main() == 0

    data = json.loads(output_path.read_text(encoding="utf-8"))
    tqqq = next(candidate for candidate in data["candidates"] if candidate["symbol"] == "TQQQ")
    assert tqqq["catalyst_record"]["event_type"] == "macro"
    assert tqqq["catalyst_record"]["source_title"] == "Risk-on macro event"
    assert data["audit"]["catalyst_feed_symbols"] == ["TQQQ"]


def test_cli_accepts_positions_file_for_existing_exposure(tmp_path, monkeypatch):
    positions_path = tmp_path / "positions.json"
    output_path = tmp_path / "stock_positions_run.json"
    positions_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "ALPHA",
                    "market_value": 250.0,
                    "sector": "Unknown",
                    "correlation_group": "ALPHA",
                    "entry_price": 100.0,
                    "opened_at": "2026-08-01",
                    "quantity": 2.5,
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stock-lab",
            "--synthetic",
            "--symbols",
            "ALPHA",
            "--positions-file",
            str(positions_path),
            "--output",
            str(output_path),
        ],
    )

    assert cli.main() == 0

    data = json.loads(output_path.read_text(encoding="utf-8"))
    assert data["portfolio"]["positions"][0]["symbol"] == "ALPHA"
    assert data["portfolio"]["positions"][0]["entry_price"] == 100.0
    assert data["portfolio"]["positions"][0]["opened_at"] == "2026-08-01"
    assert data["portfolio"]["positions"][0]["quantity"] == 2.5
    assert data["portfolio_risk"]["existing_position_value"] == 250.0
    assert data["portfolio_risk"]["existing_correlation_group_exposure"]["ALPHA"] == 250.0
    assert data["position_reviews"]


def test_cli_marks_live_runs_as_requiring_fresh_data(tmp_path, monkeypatch):
    output_path = tmp_path / "live_run.json"

    class FakeLiveProvider:
        def get_price_history(self, symbols, lookback_days):
            from stock_lab.data import SyntheticDataProvider

            return SyntheticDataProvider(symbols=symbols).get_price_history(symbols, lookback_days)

    monkeypatch.setattr("stock_lab.cli.YFinanceDataProvider", FakeLiveProvider)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stock-lab",
            "--live",
            "--symbols",
            "ALPHA",
            "--output",
            str(output_path),
        ],
    )

    assert cli.main() == 0

    data = json.loads(output_path.read_text(encoding="utf-8"))
    assert data["config"]["require_fresh_data"] is True


def test_cli_can_run_discovery_before_research(tmp_path, monkeypatch):
    output_path = tmp_path / "discovered_run.json"
    discovery_path = tmp_path / "discovery.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stock-lab",
            "--synthetic",
            "--discover",
            "--discovery-symbols",
            "ALPHA,BETA,QQQ",
            "--symbols",
            "ALPHA,BETA",
            "--max-discovered-symbols",
            "2",
            "--discovery-output",
            str(discovery_path),
            "--output",
            str(output_path),
        ],
    )

    assert cli.main() == 0

    data = json.loads(output_path.read_text(encoding="utf-8"))
    discovery = json.loads(discovery_path.read_text(encoding="utf-8"))
    assert discovery["selected_symbols"]
    assert data["discovery"]["selected_symbols"] == discovery["selected_symbols"]
    assert data["config"]["universe"] == discovery["selected_symbols"]
    assert "Discovery Funnel" in output_path.with_suffix(".md").read_text(encoding="utf-8")


def test_cli_can_record_decision_ledger_for_run(tmp_path, monkeypatch):
    output_path = tmp_path / "stock_run.json"
    ledger_path = tmp_path / "decision_ledger.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stock-lab",
            "--synthetic",
            "--symbols",
            "ALPHA,BETA",
            "--decision-ledger",
            str(ledger_path),
            "--output",
            str(output_path),
        ],
    )

    assert cli.main() == 0

    entries = json.loads(ledger_path.read_text(encoding="utf-8"))
    data = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(entries) == 1
    assert entries[0]["run_fingerprint"] == data["audit"]["run_fingerprint"]
    assert entries[0]["decision_hash"]


def test_cli_can_verify_saved_report_against_decision_ledger(tmp_path, monkeypatch):
    output_path = tmp_path / "stock_run.json"
    ledger_path = tmp_path / "decision_ledger.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stock-lab",
            "--synthetic",
            "--symbols",
            "ALPHA,BETA",
            "--decision-ledger",
            str(ledger_path),
            "--output",
            str(output_path),
        ],
    )
    assert cli.main() == 0

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stock-lab",
            "--decision-ledger",
            str(ledger_path),
            "--verify-report",
            str(output_path),
        ],
    )

    assert cli.main() == 0
