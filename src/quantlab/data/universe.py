"""Starter universes. Edit freely or add your own lists.

Note on survivorship bias: lists of today's stocks exclude companies that were
delisted, so backtests on them look better than reality. ETF universes are
much less affected, which is why they are the default research playground.
"""

UNIVERSES: dict[str, list[str]] = {
    # US sector SPDRs (XLC and XLRE start 2018 and 2015)
    "us_sectors": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"],
    # Cross-asset ETFs: equities, bonds, credit, real estate, commodities, gold
    "global_assets": ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "SHY", "LQD", "HYG",
                      "TIP", "VNQ", "GLD", "DBC"],
    # US factor ETFs
    "us_factors": ["SPY", "MTUM", "QUAL", "USMV", "VLUE", "SIZE"],
    # LSE-listed ETFs commonly available on Trading 212 (GBP lines, no stamp duty)
    "uk_etfs": ["VUSA.L", "VWRL.L", "ISF.L", "EQQQ.L", "VFEM.L", "IGLT.L", "SGLN.L", "VMID.L",
                "INRG.L", "SEMI.L"],
    # Large US stocks (survivorship-biased: use for prototyping only)
    "us_megacaps": ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "BRK-B", "JPM", "JNJ", "V",
                    "PG", "XOM", "UNH", "HD", "MA", "KO", "PEP", "COST", "AVGO", "LLY"],
    # Large FTSE 100 stocks (survivorship-biased; 0.5% stamp duty on buys)
    "uk_largecaps": ["AZN.L", "SHEL.L", "HSBA.L", "ULVR.L", "BP.L", "GSK.L", "RIO.L", "REL.L",
                     "DGE.L", "BATS.L", "LSEG.L", "NG.L", "BARC.L", "LLOY.L", "VOD.L"],
    # Signal-only series (not tradeable on T212 Invest): indices, volatility, FX, crypto
    "signals": ["^GSPC", "^VIX", "^FTSE", "GBPUSD=X", "EURUSD=X", "BTC-USD", "^TNX"],
    # Offline demo universe for the synthetic provider
    "demo": [f"SYN{i:02d}" for i in range(1, 13)],
}


def get_universe(name_or_list: str | list[str]) -> list[str]:
    if isinstance(name_or_list, list):
        return name_or_list
    if name_or_list in UNIVERSES:
        return list(UNIVERSES[name_or_list])
    # comma-separated symbols
    return [s.strip() for s in name_or_list.split(",") if s.strip()]
