"""Parse Schwab transaction-history CSV exports into a normalized DataFrame.

Schwab's "Export" on the History page produces a CSV like:

    "Transactions  for account ...XXX as of 08/26/2026 ..."
    "Date","Action","Symbol","Description","Quantity","Price","Fees & Comm","Amount"
    "08/12/2026","Buy","AAPL","APPLE INC","10","$225.10","$0.00","-$2251.00"
    ...

Quirks handled here:
- a preamble line before the header, and a trailing disclaimer line
- $ signs, commas, parentheses-negatives in numeric fields
- "as of MM/DD/YYYY" suffixes on dates for pending rows
- option symbols like "AAPL 09/19/2026 230.00 C" (OCC-ish display format)

Normalized output columns:
    date (Timestamp), action (str), symbol (str), description (str),
    quantity (float, signed +buy/-sell), price (float), fees (float),
    amount (float, signed cash impact), asset_type ("equity"|"option"|"cash"),
    underlying, expiry, strike, opt_type ("C"/"P") for options.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Actions that change share/contract counts, and the sign of the quantity.
_BUY_ACTIONS = {"buy", "buy to open", "buy to close", "reinvest shares"}
_SELL_ACTIONS = {"sell", "sell to open", "sell to close", "sell short"}
_CASH_ACTIONS = {
    "dividend", "qualified dividend", "non-qualified div", "cash dividend",
    "bank interest", "credit interest", "moneylink transfer", "wire funds",
    "journal", "misc cash entry", "service fee", "adr mgmt fee",
    "reinvest dividend", "pr yr div reinvest", "qual div reinvest",
}

_OPTION_SYMBOL_RE = re.compile(
    r"^(?P<underlying>[A-Z.\-/]+)\s+(?P<expiry>\d{2}/\d{2}/\d{4})\s+"
    r"(?P<strike>\d+(?:\.\d+)?)\s+(?P<opt_type>[CP])$"
)


def _clean_number(raw: str) -> float:
    """'-$2,251.00' -> -2251.0 ; '($15.30)' -> -15.3 ; '' -> nan."""
    s = str(raw).strip().replace("$", "").replace(",", "")
    if not s or s.upper() in ("N/A", "--"):
        return np.nan
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1]
    try:
        val = float(s)
    except ValueError:
        return np.nan
    return -val if neg else val


def _clean_date(raw: str) -> pd.Timestamp:
    # "08/12/2026 as of 08/10/2026" -> take the first date
    s = str(raw).strip().split(" as of ")[0]
    return pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")


def _classify(action: str, symbol: str) -> str:
    a = action.lower().strip()
    if _OPTION_SYMBOL_RE.match(symbol.strip()):
        return "option"
    if a in _CASH_ACTIONS or not symbol.strip():
        return "cash"
    return "equity"


def parse_transactions(path: str | Path) -> pd.DataFrame:
    """Parse a Schwab transaction CSV export. Returns rows sorted by date."""
    text = Path(path).read_text(encoding="utf-8-sig")

    # Find the header row (Schwab prepends a title line; some exports don't).
    lines = text.splitlines()
    header_idx = next(
        (i for i, ln in enumerate(lines) if "Date" in ln and "Action" in ln and "Amount" in ln),
        None,
    )
    if header_idx is None:
        raise ValueError(f"{path}: could not find Schwab CSV header row (Date/Action/Amount)")

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    rows = []
    for rec in reader:
        rec = {(k or "").strip(): (v or "").strip() for k, v in rec.items()}
        date = _clean_date(rec.get("Date", ""))
        if pd.isna(date):  # trailing disclaimer / total rows
            continue
        action = rec.get("Action", "")
        symbol = rec.get("Symbol", "")
        qty = _clean_number(rec.get("Quantity", ""))
        a = action.lower().strip()
        if a in _SELL_ACTIONS and qty > 0:
            qty = -qty
        elif a not in _BUY_ACTIONS and a not in _SELL_ACTIONS:
            qty = qty if not np.isnan(qty) else 0.0

        asset_type = _classify(action, symbol)
        m = _OPTION_SYMBOL_RE.match(symbol)
        rows.append({
            "date": date,
            "action": action,
            "symbol": symbol,
            "description": rec.get("Description", ""),
            "quantity": 0.0 if np.isnan(qty) else qty,
            "price": _clean_number(rec.get("Price", "")),
            "fees": _clean_number(rec.get("Fees & Comm", rec.get("Fees", ""))) or 0.0,
            "amount": _clean_number(rec.get("Amount", "")),
            "asset_type": asset_type,
            "underlying": m["underlying"] if m else (symbol if asset_type == "equity" else ""),
            "expiry": pd.to_datetime(m["expiry"], format="%m/%d/%Y") if m else pd.NaT,
            "strike": float(m["strike"]) if m else np.nan,
            "opt_type": m["opt_type"] if m else "",
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"{path}: no transaction rows parsed")
    df["fees"] = df["fees"].fillna(0.0)
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def current_positions(tx: pd.DataFrame) -> pd.DataFrame:
    """Net share counts per equity symbol from a transaction history.

    Options are excluded (expiries make 'current' ambiguous without a date);
    use the equity book for risk analytics.
    """
    eq = tx[tx["asset_type"] == "equity"]
    pos = eq.groupby("symbol")["quantity"].sum()
    pos = pos[pos.abs() > 1e-9].rename("shares")
    return pos.reset_index()
