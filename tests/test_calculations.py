# tests/test_calculations.py
"""
Tests for the numerical pre-computations that feed into the D-Wave model.

All expected values are hand-computed from the 3-stock fixture:

    prices         = [10, 20, 50]
    avg_returns    = [ 1,  2,  3]
    cov_matrix     = [[4,2,1], [2,5,3], [1,3,6]]
    holdings       = [ 5,  0,  2]
    budget         = 200
    alpha          = 0.5
"""

import numpy as np
import pytest


class TestRiskMatrixQ:
    """
    Q[r,s] = alpha * p[r] * sigma[r,s] * p[s]
           = alpha * outer(p, p) * sigma

    Hand-computed:
        outer(p, p) = [[100, 200, 500],
                       [200, 400, 1000],
                       [500, 1000, 2500]]

        outer * sigma = [[400,  400,  500],
                         [400, 2000, 3000],
                         [500, 3000, 15000]]

        Q = 0.5 * above = [[200,  200,  250],
                           [200, 1000, 1500],
                           [250, 1500, 7500]]
    """

    def test_q_matrix_values(self, stock_data):
        """Q matrix matches the hand-computed expectation."""
        d = stock_data
        Q = d["alpha"] * np.outer(d["prices"], d["prices"]) * d["cov_matrix"]

        expected = np.array([
            [200.0,  200.0,  250.0],
            [200.0, 1000.0, 1500.0],
            [250.0, 1500.0, 7500.0],
        ])
        np.testing.assert_array_almost_equal(Q, expected)

    def test_q_matrix_is_symmetric(self, stock_data):
        """Q must be symmetric since sigma is symmetric."""
        d = stock_data
        Q = d["alpha"] * np.outer(d["prices"], d["prices"]) * d["cov_matrix"]
        np.testing.assert_array_equal(Q, Q.T)

    def test_q_matrix_is_positive_semidefinite(self, stock_data):
        """Q must be PSD because alpha > 0 and sigma is PSD."""
        d = stock_data
        Q = d["alpha"] * np.outer(d["prices"], d["prices"]) * d["cov_matrix"]
        eigenvalues = np.linalg.eigvalsh(Q)
        assert np.all(eigenvalues >= -1e-10)

    def test_q_scales_with_alpha(self, stock_data):
        """Doubling alpha doubles every entry of Q."""
        d = stock_data
        Q1 = d["alpha"] * np.outer(d["prices"], d["prices"]) * d["cov_matrix"]
        Q2 = (2 * d["alpha"]) * np.outer(d["prices"], d["prices"]) * d["cov_matrix"]
        np.testing.assert_array_almost_equal(Q2, 2 * Q1)


class TestLinearReturnCoefficients:
    """
    l[s] = avg_returns[s] * prices[s]

    Hand-computed:
        l = [1*10, 2*20, 3*50] = [10, 40, 150]
    """

    def test_linear_coefficients(self, stock_data):
        """Linear return vector matches the hand-computed expectation."""
        d = stock_data
        lin = d["avg_returns"] * d["prices"]
        np.testing.assert_array_equal(lin, [10.0, 40.0, 150.0])

    def test_linear_higher_return_dominates(self, stock_data):
        """Stock C (highest return * price) has the largest coefficient."""
        d = stock_data
        lin = d["avg_returns"] * d["prices"]
        assert np.argmax(lin) == 2


class TestUpperBounds:
    """
    UB[s] = floor(budget / prices[s]) + holdings[s] + 1

    Hand-computed:
        floor(200/10) + 5 + 1 = 26
        floor(200/20) + 0 + 1 = 11
        floor(200/50) + 2 + 1 =  7
    """

    def test_upper_bounds(self, stock_data):
        """Per-stock upper bounds match the hand-computed expectation."""
        d = stock_data
        ub = (
            np.floor(d["budget"] / d["prices"]) + d["initial_holdings"] + 1
        ).astype(int)
        np.testing.assert_array_equal(ub, [26, 11, 7])

    def test_upper_bounds_exceed_initial_holdings(self, stock_data):
        """Every upper bound is strictly greater than its initial holdings."""
        d = stock_data
        ub = (
            np.floor(d["budget"] / d["prices"]) + d["initial_holdings"] + 1
        ).astype(int)
        assert np.all(ub > d["initial_holdings"])

    def test_upper_bounds_non_negative(self, stock_data):
        """All upper bounds are positive (at least 1)."""
        d = stock_data
        ub = (
            np.floor(d["budget"] / d["prices"]) + d["initial_holdings"] + 1
        ).astype(int)
        assert np.all(ub >= 1)


class TestObjectiveHandCalculation:
    """
    For x = [5, 0, 2], verify the objective by direct computation.

    Q @ x = [200*5+200*0+250*2, 200*5+1000*0+1500*2, 250*5+1500*0+7500*2]
          = [1500, 4000, 16250]

    x^T (Q @ x) = 5*1500 + 0*4000 + 2*16250 = 40000

    l^T x = 10*5 + 40*0 + 150*2 = 350

    objective = 40000 - 350 = 39650
    """

    def test_risk_term(self, stock_data):
        """x^T Q x for x=[5,0,2] equals 40000."""
        d = stock_data
        Q = d["alpha"] * np.outer(d["prices"], d["prices"]) * d["cov_matrix"]
        x = np.array([5.0, 0.0, 2.0])
        risk = x @ Q @ x
        assert risk == pytest.approx(40000.0)

    def test_return_term(self, stock_data):
        """l^T x for x=[5,0,2] equals 350."""
        d = stock_data
        lin = d["avg_returns"] * d["prices"]
        x = np.array([5.0, 0.0, 2.0])
        ret = lin @ x
        assert ret == pytest.approx(350.0)

    def test_full_objective(self, stock_data):
        """objective = risk - return = 40000 - 350 = 39650."""
        d = stock_data
        Q = d["alpha"] * np.outer(d["prices"], d["prices"]) * d["cov_matrix"]
        lin = d["avg_returns"] * d["prices"]
        x = np.array([5.0, 0.0, 2.0])
        objective = (x @ Q @ x) - (lin @ x)
        assert objective == pytest.approx(39650.0)

    def test_zero_holdings_objective(self, stock_data):
        """All-zero holdings give an objective of zero."""
        d = stock_data
        Q = d["alpha"] * np.outer(d["prices"], d["prices"]) * d["cov_matrix"]
        lin = d["avg_returns"] * d["prices"]
        x = np.zeros(3)
        objective = (x @ Q @ x) - (lin @ x)
        assert objective == pytest.approx(0.0)


class TestBudgetConstraintCalculation:
    """
    Budget constraint: sum(p * (x - x0)) <= B

    For x=[5,0,2], x0=[5,0,2]: cost = 0 <= 200  (within budget)
    For x=[25,10,7], x0=[5,0,2]: cost = 10*20+20*10+50*5 = 200+200+250 = 650 > 200
    """

    def test_no_change_within_budget(self, stock_data):
        """Keeping initial holdings costs nothing."""
        d = stock_data
        x = np.array([5.0, 0.0, 2.0])
        cost = np.sum(d["prices"] * (x - d["initial_holdings"]))
        assert cost == pytest.approx(0.0)
        assert cost <= d["budget"]

    def test_max_purchase_exceeds_budget(self, stock_data):
        """Buying up to upper bounds exceeds the budget."""
        d = stock_data
        x = np.array([25.0, 10.0, 7.0])
        cost = np.sum(d["prices"] * (x - d["initial_holdings"]))
        assert cost == pytest.approx(650.0)
        assert cost > d["budget"]

    def test_partial_purchase_within_budget(self, stock_data):
        """A modest purchase stays within budget."""
        d = stock_data
        x = np.array([5.0, 3.0, 2.0])
        cost = np.sum(d["prices"] * (x - d["initial_holdings"]))
        assert cost == pytest.approx(60.0)
        assert cost <= d["budget"]
