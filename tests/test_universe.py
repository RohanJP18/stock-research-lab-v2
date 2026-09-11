from stock_lab.universe import ListedEquityUniverseProvider


def test_universe_parser_keeps_equities_and_excludes_non_equity_listings():
    text = "\n".join(
        [
            "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares",
            "GOOD|Good Corp - Common Stock|Q|N|N|100|N|N",
            "FUND|A Fund ETF|G|N|N|100|Y|N",
            "WARR|Good Corp Warrant|Q|N|N|100|N|N",
            "TEST|Test Corp - Common Stock|Q|Y|N|100|N|N",
            "PREF$A|Good Corp Preferred Stock|Q|N|N|100|N|N",
            "File Creation Time: 2026-09-11 00:00",
        ]
    )
    provider = ListedEquityUniverseProvider()

    records = list(provider._records(text))
    securities = [
        provider._parse_record(record, "test")
        for record in records
    ]

    assert securities[0].symbol == "GOOD"
    assert securities[1] is None
    assert securities[2] is None
    assert securities[3] is None
    assert securities[4] is None


def test_universe_parser_normalizes_share_symbols():
    provider = ListedEquityUniverseProvider()
    record = {
        "ACT Symbol": "BRK/B",
        "Security Name": "Berkshire Hathaway Class B Common Stock",
        "Exchange": "N",
        "ETF": "N",
        "Test Issue": "N",
    }

    security = provider._parse_record(record, "test")

    assert security.symbol == "BRK-B"
