# tests/test_load_data.py
"""
Tests for the ``load_data`` function — CSV parsing, ticker alignment,
holdings parsing, and input-validation edge cases.
"""

import sys

import numpy as np
import pytest

sys.path.insert(0, ".")
from main import load_data


class TestLoadDataHappyPath:
    """Verify correct loading from well-formed CSV files."""

    def test_tickers_match_csv_order(self, csv_dir):
        """Returned tickers list preserves row order from stocks.csv."""
        tickers, *_ = load_data(csv_dir["stocks_csv"], csv_dir["covariance_csv"], [])
        assert tickers == ["A", "B", "C"]

    def test_prices_parsed(self, csv_dir):
        """Prices array matches CSV values."""
        _, prices, *_ = load_data(csv_dir["stocks_csv"], csv_dir["covariance_csv"], [])
        np.testing.assert_array_equal(prices, [10.0, 20.0, 50.0])

    def test_avg_returns_parsed(self, csv_dir):
        """Average returns array matches CSV values."""
        _, _, avg_returns, *_ = load_data(
            csv_dir["stocks_csv"], csv_dir["covariance_csv"], []
        )
        np.testing.assert_array_equal(avg_returns, [1.0, 2.0, 3.0])

    def test_covariance_shape_and_values(self, csv_dir):
        """Covariance matrix is n x n and symmetric."""
        _, _, _, cov, _ = load_data(
            csv_dir["stocks_csv"], csv_dir["covariance_csv"], []
        )
        assert cov.shape == (3, 3)
        np.testing.assert_array_equal(cov, cov.T)

    def test_covariance_diagonal(self, csv_dir):
        """Diagonal of the covariance matrix equals stock variances."""
        _, _, _, cov, _ = load_data(
            csv_dir["stocks_csv"], csv_dir["covariance_csv"], []
        )
        np.testing.assert_array_equal(np.diag(cov), [4.0, 5.0, 6.0])


class TestLoadDataHoldings:
    """Verify holdings parsing from TICKER:SHARES CLI args."""

    def test_no_holdings_defaults_to_zero(self, csv_dir):
        """When no holdings are given, all entries are zero."""
        *_, holdings = load_data(
            csv_dir["stocks_csv"], csv_dir["covariance_csv"], []
        )
        np.testing.assert_array_equal(holdings, [0.0, 0.0, 0.0])

    def test_partial_holdings(self, csv_dir):
        """Only specified tickers have non-zero holdings."""
        *_, holdings = load_data(
            csv_dir["stocks_csv"], csv_dir["covariance_csv"], ["A:5", "C:2"]
        )
        np.testing.assert_array_equal(holdings, [5.0, 0.0, 2.0])

    def test_all_holdings(self, csv_dir):
        """All tickers specified."""
        *_, holdings = load_data(
            csv_dir["stocks_csv"], csv_dir["covariance_csv"],
            ["A:3", "B:7", "C:1"],
        )
        np.testing.assert_array_equal(holdings, [3.0, 7.0, 1.0])

    def test_zero_holdings_explicit(self, csv_dir):
        """Explicitly passing 0 shares is valid."""
        *_, holdings = load_data(
            csv_dir["stocks_csv"], csv_dir["covariance_csv"], ["B:0"]
        )
        np.testing.assert_array_equal(holdings, [0.0, 0.0, 0.0])


class TestLoadDataValidation:
    """Verify load_data rejects invalid input."""

    def test_invalid_ticker_exits(self, csv_dir):
        """A ticker not in stocks.csv causes a SystemExit."""
        with pytest.raises(SystemExit, match="not found"):
            load_data(csv_dir["stocks_csv"], csv_dir["covariance_csv"], ["Z:10"])

    def test_bad_format_exits(self, csv_dir):
        """A holdings entry without ':' causes a SystemExit."""
        with pytest.raises(SystemExit, match="Invalid holding format"):
            load_data(csv_dir["stocks_csv"], csv_dir["covariance_csv"], ["bad"])
