from __future__ import annotations

import csv
import io
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from urllib.request import Request, urlopen


NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"


@dataclass(frozen=True)
class ListedSecurity:
    symbol: str
    name: str
    exchange: str
    source: str
    etf: bool = False


@dataclass
class UniverseSnapshot:
    symbols: list[str]
    securities: list[ListedSecurity]
    fetched_at: str
    sources: list[str] = field(default_factory=list)
    excluded_count: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "symbols": self.symbols,
            "securities": [asdict(security) for security in self.securities],
            "fetched_at": self.fetched_at,
            "sources": self.sources,
            "excluded_count": self.excluded_count,
        }


class ListedEquityUniverseProvider:
    """Fetch active US exchange-listed equity symbols from Nasdaq Trader directories."""

    def __init__(self, timeout_seconds: int = 30):
        self.timeout_seconds = timeout_seconds

    def fetch(self) -> UniverseSnapshot:
        securities: list[ListedSecurity] = []
        excluded_count = 0
        for url in (NASDAQ_LISTED_URL, OTHER_LISTED_URL):
            text = self._download(url)
            for record in self._records(text):
                security = self._parse_record(record, url)
                if security is None:
                    excluded_count += 1
                    continue
                securities.append(security)

        unique: dict[str, ListedSecurity] = {}
        for security in securities:
            unique.setdefault(security.symbol, security)
        ordered = sorted(unique.values(), key=lambda item: item.symbol)
        return UniverseSnapshot(
            symbols=[security.symbol for security in ordered],
            securities=ordered,
            fetched_at=datetime.now(timezone.utc).isoformat(),
            sources=[NASDAQ_LISTED_URL, OTHER_LISTED_URL],
            excluded_count=excluded_count,
        )

    def _download(self, url: str) -> str:
        request = Request(url, headers={"User-Agent": "stock-research-lab/0.1"})
        with urlopen(request, timeout=self.timeout_seconds) as response:
            return response.read().decode("utf-8-sig")

    def _records(self, text: str):
        rows = [line for line in text.splitlines() if line and not line.startswith("File Creation Time")]
        return csv.DictReader(io.StringIO("\n".join(rows)), delimiter="|")

    def _parse_record(self, record: dict[str, str], source: str) -> ListedSecurity | None:
        symbol = (record.get("Symbol") or record.get("ACT Symbol") or "").strip().upper()
        name = (record.get("Security Name") or "").strip()
        test_issue = (record.get("Test Issue") or "Y").strip().upper()
        etf = (record.get("ETF") or "N").strip().upper() == "Y"
        if (
            not symbol
            or any(character in symbol for character in "$^= ")
            or test_issue != "N"
            or etf
            or self._is_non_equity_security(name)
        ):
            return None
        return ListedSecurity(
            symbol=self._normalize_symbol(symbol),
            name=name,
            exchange=(record.get("Exchange") or "NASDAQ").strip().upper(),
            source=source,
            etf=etf,
        )

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        return symbol.replace("/", "-").replace(".", "-")

    @staticmethod
    def _is_non_equity_security(name: str) -> bool:
        upper = name.upper()
        excluded_terms = (
            " ETF",
            "ETN",
            "WARRANT",
            "RIGHT",
            " UNIT",
            "UNITS",
            "PREFERRED",
            "DEBENTURE",
            "NOTE",
            "BOND",
            "CERTIFICATE",
        )
        return any(term in upper for term in excluded_terms)
