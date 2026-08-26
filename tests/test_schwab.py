from pathlib import Path

import pandas as pd
import pytest

from quantfolio.data.schwab import current_positions, parse_transactions

FIXTURE = Path(__file__).parent.parent / "data/fixtures/sample_schwab_transactions.csv"


@pytest.fixture(scope="module")
def tx():
    return parse_transactions(FIXTURE)


def test_row_count_excludes_preamble_and_total(tx):
    assert len(tx) == 13  # 14 data-ish lines minus the "Transactions Total" row


def test_dollar_and_negative_parsing(tx):
    aapl_buy = tx[(tx.symbol == "AAPL") & (tx.date == "2023-01-03")].iloc[0]
    assert aapl_buy.amount == -2501.40
    assert aapl_buy.price == 125.07


def test_sell_quantity_is_negative(tx):
    sell = tx[(tx.symbol == "AAPL") & (tx.action == "Sell")].iloc[0]
    assert sell.quantity == -5


def test_as_of_date_suffix(tx):
    interest = tx[tx.action == "Bank Interest"].iloc[0]
    assert interest.date == pd.Timestamp("2024-12-16")
    assert interest.asset_type == "cash"


def test_option_symbol_parsed(tx):
    opt = tx[tx.asset_type == "option"]
    assert len(opt) == 2
    sto = opt[opt.action == "Sell to Open"].iloc[0]
    assert sto.underlying == "AAPL"
    assert sto.strike == 195.0
    assert sto.opt_type == "C"
    assert sto.expiry == pd.Timestamp("2023-12-15")
    assert sto.quantity == -1  # sell to open is short


def test_dividend_is_cash_not_equity(tx):
    div = tx[tx.action == "Qualified Dividend"].iloc[0]
    assert div.asset_type == "cash"
    assert div.amount == 8.16


def test_current_positions(tx):
    pos = current_positions(tx).set_index("symbol")["shares"]
    assert pos["AAPL"] == 20  # 20 - 5 + 5
    assert pos["MSFT"] == 16  # 12 + 4
    assert pos["NVDA"] == 10  # 15 - 5
    assert pos["SPY"] == 10
    assert pos["VTI"] == 8
    assert "AAPL 12/15/2023 195.00 C" not in pos.index


def test_sorted_by_date(tx):
    assert tx["date"].is_monotonic_increasing
