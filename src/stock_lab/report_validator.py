from __future__ import annotations

from stock_lab.execution import ExecutionGate
from stock_lab.models import ResearchReport


class ReportValidationError(ValueError):
    pass


def validate_report(report: ResearchReport) -> None:
    errors: list[str] = []
    run_fingerprint = str(report.audit.get("run_fingerprint", ""))
    config_fingerprint = str(report.audit.get("config_fingerprint", ""))
    data_fingerprint = str(report.audit.get("data_fingerprint", ""))

    for name, value in {
        "run_fingerprint": run_fingerprint,
        "config_fingerprint": config_fingerprint,
        "data_fingerprint": data_fingerprint,
    }.items():
        if len(value) != 16:
            errors.append(f"{name} must be a 16-character fingerprint")

    if report.proposals:
        _validate_proposal_report(report, run_fingerprint, errors)
    else:
        _validate_no_order_report(report, errors)
    _validate_strategy_sweep(report, errors)
    _validate_account_risk(report, errors)
    _validate_position_reviews(report, errors)

    if errors:
        raise ReportValidationError("; ".join(errors))


def _validate_proposal_report(report: ResearchReport, run_fingerprint: str, errors: list[str]) -> None:
    expected = ExecutionGate().expected_approval_phrase(report.proposals, run_fingerprint=run_fingerprint)
    if report.execution_approval_phrase != expected:
        errors.append("approval phrase must exactly match proposals and run fingerprint")

    risk_status = str(report.risk_gate.get("status", ""))
    if risk_status not in {"passed", "passed_with_warnings"}:
        errors.append(f"proposal report cannot have risk gate status {risk_status or 'missing'}")
    if int(report.risk_gate.get("accepted_count", -1)) != len(report.proposals):
        errors.append("risk gate accepted_count must match proposal count")
    if int(report.risk_gate.get("blocked_count", 0)) != 0:
        errors.append("proposal report cannot include blocked orders")

    proposal_hashes = [order.proposal_hash() for order in report.proposals]
    if len(proposal_hashes) != len(set(proposal_hashes)):
        errors.append("proposal hashes must be unique")

    total_deployment = round(sum(order.dollar_amount for order in report.proposals), 2)
    recorded_deployment = round(float(report.portfolio_risk.get("total_deployment", total_deployment)), 2)
    if recorded_deployment != total_deployment:
        errors.append("portfolio risk total deployment must match proposal slate deployment")

    candidate_by_symbol = {candidate.symbol: candidate for candidate in report.candidates}
    for order in report.proposals:
        if order.dollar_amount <= 0:
            errors.append(f"{order.symbol} proposal amount must be positive")
        candidate = candidate_by_symbol.get(order.symbol)
        if candidate is None:
            errors.append(f"{order.symbol} proposal must have a matching candidate")
        elif candidate.validation_status == "fail":
            errors.append(f"{order.symbol} proposal references a failed validation candidate")


def _validate_no_order_report(report: ResearchReport, errors: list[str]) -> None:
    if report.execution_approval_phrase != "No orders proposed":
        errors.append("no-order report approval phrase must be exactly: No orders proposed")

    risk_status = str(report.risk_gate.get("status", ""))
    if risk_status not in {"no_orders", "blocked"}:
        errors.append(f"no-order report cannot have risk gate status {risk_status or 'missing'}")

    total_deployment = round(float(report.portfolio_risk.get("total_deployment", 0.0)), 2)
    if risk_status == "no_orders" and total_deployment != 0.0:
        errors.append("no-order report deployment must be 0")


def _validate_strategy_sweep(report: ResearchReport, errors: list[str]) -> None:
    symbols = report.strategy_sweep.get("symbols_analyzed", [])
    if not symbols:
        return
    if not isinstance(symbols, list):
        errors.append("strategy sweep symbols_analyzed must be a list")
        return

    required_best_fields = {
        "variant_id",
        "out_of_sample_positive_ratio",
        "out_of_sample_worst_return",
        "robustness_score",
    }
    for item in symbols:
        if not isinstance(item, dict):
            errors.append("strategy sweep entries must be objects")
            continue
        best = item.get("best_variant", {})
        if not best:
            continue
        if not isinstance(best, dict):
            errors.append("strategy sweep best_variant must be an object")
            continue
        missing = required_best_fields - set(best)
        if missing:
            errors.append(f"strategy sweep best_variant missing {', '.join(sorted(missing))}")
        for field in required_best_fields - {"variant_id"}:
            if field in best:
                try:
                    float(best[field])
                except (TypeError, ValueError):
                    errors.append(f"strategy sweep {field} must be numeric")


def _validate_account_risk(report: ResearchReport, errors: list[str]) -> None:
    account_risk = report.portfolio_risk.get("account_risk", {})
    if not account_risk:
        return
    if not isinstance(account_risk, dict):
        errors.append("account risk must be an object")
        return
    account_flags = [str(flag) for flag in account_risk.get("risk_flags", [])]
    portfolio_flags = [str(flag) for flag in report.portfolio_risk.get("risk_flags", [])]
    for flag in account_flags:
        if flag not in portfolio_flags:
            errors.append(f"account risk flag {flag} must be included in portfolio risk flags")
    if account_risk.get("trading_allowed") is False and report.risk_gate.get("status") != "blocked":
        errors.append("account risk paused trading but report risk gate is not blocked")


def _validate_position_reviews(report: ResearchReport, errors: list[str]) -> None:
    reviews = report.position_reviews
    if not reviews:
        return
    if not isinstance(reviews, list):
        errors.append("position review section must be a list")
        return
    position_symbols = {position.symbol.upper() for position in report.portfolio.positions}
    allowed_actions = {"hold", "trim", "exit", "review"}
    for review in reviews:
        if not isinstance(review, dict):
            errors.append("position review entries must be objects")
            continue
        symbol = str(review.get("symbol", "")).upper()
        if not symbol:
            errors.append("position review missing symbol")
        elif symbol not in position_symbols:
            errors.append(f"position review for {symbol} has no matching portfolio position")
        action = str(review.get("action", "")).lower()
        if action not in allowed_actions:
            errors.append(f"position review {symbol or 'unknown'} has invalid action {action or 'missing'}")
        triggers = review.get("triggers", [])
        if not isinstance(triggers, list) or not triggers:
            errors.append(f"position review {symbol or 'unknown'} must include triggers")
        if not str(review.get("reason", "")).strip():
            errors.append(f"position review {symbol or 'unknown'} must include reason")
        current_price = review.get("current_price")
        if current_price is not None:
            try:
                if float(current_price) <= 0:
                    errors.append(f"position review {symbol or 'unknown'} current_price must be positive")
            except (TypeError, ValueError):
                errors.append(f"position review {symbol or 'unknown'} current_price must be numeric")
