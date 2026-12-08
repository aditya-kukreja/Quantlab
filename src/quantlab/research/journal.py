"""Hypothesis journal: write the idea down before you test it."""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

TEMPLATE = """# {title}

Date: {today}
Status: idea   <!-- idea | testing | rejected | paper | live | retired -->

## Hypothesis
What inefficiency or behaviour should create this edge? Who is on the other side of the trade, and why do they keep losing?

## Signal and rules
- Universe:
- Signal (exact formula):
- Entry / exit:
- Expected holding period:
- Rebalance frequency:

## Prediction (fill in BEFORE running a backtest)
- Expected Sharpe (after costs):
- Expected annual turnover:
- What result would make me reject this idea?

## Tests run
| Run folder | Params | Sharpe | Max DD | Notes |
| --- | --- | --- | --- | --- |

## Robustness checks
- [ ] Signal IC positive at the intended horizon (research.alpha.ic_summary)
- [ ] Works across neighbouring parameter values, not just one
- [ ] Works on a second universe or market
- [ ] Survives 2x the assumed costs
- [ ] Walk-forward out-of-sample Sharpe at least half the in-sample Sharpe
- [ ] Deflated Sharpe probability above 0.90 given the number of variants tried
- [ ] Held-out final period (last 2 years) checked once, at the end

## Decision
"""


def new_idea(title: str, folder: str | Path = "research/ideas") -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60]
    path = folder / f"{date.today().isoformat()}-{slug}.md"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(TEMPLATE.format(title=title, today=date.today().isoformat()))
    return path
