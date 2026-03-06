# tests/conftest.py
"""
Shared fixtures for portfolio optimization tests.

Uses a small 3-stock universe so hand-computed expected values are tractable.

Stocks:
    A  — price $10, avg return 1.0%, holdings 5
    B  — price $20, avg return 2.0%, holdings 0
    C  — price $50, avg return 3.0%, holdings 2

Covariance matrix:
    [[4, 2, 1],
     [2, 5, 3],
     [1, 3, 6]]

Budget:  200
Alpha:   0.5
"""

import os
import textwrap

import numpy as np
import pytest


@pytest.fixture()
def stock_data():
    """
    Return raw numpy arrays for the 3-stock test universe.

    :return: Dict with prices, avg_returns, cov_matrix, initial_holdings,
             budget, alpha, and tickers.
    """
    return {
        "tickers": ["A", "B", "C"],
        "prices": np.array([10.0, 20.0, 50.0]),
        "avg_returns": np.array([1.0, 2.0, 3.0]),
        "cov_matrix": np.array([
            [4.0, 2.0, 1.0],
            [2.0, 5.0, 3.0],
            [1.0, 3.0, 6.0],
        ]),
        "initial_holdings": np.array([5.0, 0.0, 2.0]),
        "budget": 200.0,
        "alpha": 0.5,
    }


@pytest.fixture()
def csv_dir(tmp_path, stock_data):
    """
    Write the 3-stock test data to CSV files in a temporary directory.

    :return: Dict with paths to stocks_csv and covariance_csv.
    """
    stocks_csv = tmp_path / "stocks.csv"
    stocks_csv.write_text(textwrap.dedent("""\
        ticker,price,avg_monthly_return
        A,10.0,1.0
        B,20.0,2.0
        C,50.0,3.0
    """))

    cov_csv = tmp_path / "covariance.csv"
    cov_csv.write_text(textwrap.dedent("""\
        ,A,B,C
        A,4.0,2.0,1.0
        B,2.0,5.0,3.0
        C,1.0,3.0,6.0
    """))

    return {"stocks_csv": str(stocks_csv), "covariance_csv": str(cov_csv)}
