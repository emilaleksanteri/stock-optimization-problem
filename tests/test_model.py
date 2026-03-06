# tests/test_model.py
"""
Tests for the D-Wave ``Model`` object built by ``build_model``.

Verifies model shape (decisions, constraints, state sizes) and evaluates
the objective and feasibility for manually injected states. No solver
calls are made — all states are set by hand.
"""

import sys

import numpy as np
import pytest

sys.path.insert(0, ".")
from main import build_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build(stock_data, num_stocks=None):
    """
    Shortcut to build a model from the shared fixture.

    :param stock_data: The 3-stock fixture dict.
    :param num_stocks: Optional k parameter.
    :return: (model, x, y) tuple.
    """
    d = stock_data
    return build_model(
        prices=d["prices"],
        avg_returns=d["avg_returns"],
        cov_matrix=d["cov_matrix"],
        initial_holdings=d["initial_holdings"],
        budget=d["budget"],
        alpha=d["alpha"],
        num_stocks=num_stocks,
    )


def _set_state(model, x, y, x_vals, y_vals, idx=0):
    """
    Resize states if needed and inject a single (x, y) assignment.

    :param model: The locked D-Wave model.
    :param x: Integer shares symbol.
    :param y: Binary indicator symbol.
    :param x_vals: Array-like of share counts.
    :param y_vals: Array-like of buy indicators.
    :param idx: State index.
    """
    if model.states.size() <= idx:
        model.states.resize(idx + 1)
    x.set_state(idx, np.asarray(x_vals, dtype=float))
    y.set_state(idx, np.asarray(y_vals, dtype=float))


# ---------------------------------------------------------------------------
# Model structure
# ---------------------------------------------------------------------------

class TestModelShape:
    """Verify the model has the expected number of decisions and constraints."""

    def test_num_decisions(self, stock_data):
        """Model always has exactly 2 decision symbols (x and y)."""
        model, _, _ = _build(stock_data)
        assert model.num_decisions() == 2

    def test_num_constraints_without_stock_count(self, stock_data):
        """Without --num-stocks there are 3 constraints (budget, buy, sell)."""
        model, _, _ = _build(stock_data, num_stocks=None)
        assert model.num_constraints() == 3

    def test_num_constraints_with_stock_count(self, stock_data):
        """With --num-stocks there are 4 constraints."""
        model, _, _ = _build(stock_data, num_stocks=2)
        assert model.num_constraints() == 4

    def test_model_is_locked(self, stock_data):
        """build_model returns a locked model."""
        model, _, _ = _build(stock_data)
        assert model.is_locked()

    def test_decision_state_size(self, stock_data):
        """
        Decision state = (n integers + n binaries) * 8 bytes each.

        For 3 stocks: (3 + 3) * 8 = 48 bytes.
        """
        model, _, _ = _build(stock_data)
        assert model.decision_state_size() == 3 * 8 + 3 * 8  # 48

    def test_objective_is_set(self, stock_data):
        """The model has a non-None objective."""
        model, _, _ = _build(stock_data)
        assert model.objective is not None


# ---------------------------------------------------------------------------
# Objective evaluation
# ---------------------------------------------------------------------------

class TestObjectiveEvaluation:
    """
    Set known states on the model and verify the objective matches
    the hand-computed value.

    Expected objective for x=[5,0,2], y=[0,0,0]:
        risk  = x^T Q x = 40000
        ret   = l^T x   = 350
        obj   = 40000 - 350 = 39650
    """

    def test_initial_holdings_objective(self, stock_data):
        """
        Holding the initial portfolio unchanged gives objective 39650.
        """
        model, x, y = _build(stock_data)
        _set_state(model, x, y, [5, 0, 2], [0, 0, 0])
        obj = model.objective.state(0)
        assert float(obj) == pytest.approx(39650.0)

    def test_zero_holdings_objective(self, stock_data):
        """
        Holding nothing gives an objective of 0 (no risk, no return).
        """
        model, x, y = _build(stock_data)
        _set_state(model, x, y, [0, 0, 0], [0, 0, 0])
        obj = model.objective.state(0)
        assert float(obj) == pytest.approx(0.0)

    def test_single_stock_objective(self, stock_data):
        """
        Holding 1 share of stock A only.

        Q = [[200,200,250],[200,1000,1500],[250,1500,7500]]
        x = [1, 0, 0]
        risk  = 1*200*1 = 200
        ret   = 10*1 = 10
        obj   = 200 - 10 = 190
        """
        model, x, y = _build(stock_data)
        _set_state(model, x, y, [1, 0, 0], [0, 0, 0])
        obj = model.objective.state(0)
        assert float(obj) == pytest.approx(190.0)

    def test_buying_one_more_of_each(self, stock_data):
        """
        Buy one more of each stock: x=[6,1,3], y=[1,1,1].

        Q @ x = [200*6+200*1+250*3, 200*6+1000*1+1500*3, 250*6+1500*1+7500*3]
              = [2150, 6700, 25500]
        risk  = 6*2150 + 1*6700 + 3*25500 = 12900 + 6700 + 76500 = 96100
        ret   = 10*6 + 40*1 + 150*3 = 60 + 40 + 450 = 550
        obj   = 96100 - 550 = 95550
        """
        model, x, y = _build(stock_data)
        _set_state(model, x, y, [6, 1, 3], [1, 1, 1])
        obj = model.objective.state(0)
        assert float(obj) == pytest.approx(95550.0)

    def test_objective_increases_with_alpha(self, stock_data):
        """
        A higher alpha inflates the risk term, increasing the objective
        for the same holdings.
        """
        d = stock_data
        model_lo, x_lo, y_lo = build_model(
            d["prices"], d["avg_returns"], d["cov_matrix"],
            d["initial_holdings"], d["budget"], alpha=0.1, num_stocks=None,
        )
        model_hi, x_hi, y_hi = build_model(
            d["prices"], d["avg_returns"], d["cov_matrix"],
            d["initial_holdings"], d["budget"], alpha=2.0, num_stocks=None,
        )
        _set_state(model_lo, x_lo, y_lo, [5, 0, 2], [0, 0, 0])
        _set_state(model_hi, x_hi, y_hi, [5, 0, 2], [0, 0, 0])
        obj_lo = float(model_lo.objective.state(0))
        obj_hi = float(model_hi.objective.state(0))
        assert obj_hi > obj_lo


# ---------------------------------------------------------------------------
# Constraint feasibility
# ---------------------------------------------------------------------------

class TestFeasibility:
    """
    Inject states that should or should not satisfy all constraints and
    verify ``model.feasible()`` agrees.

    Fixture recap:
        prices = [10, 20, 50]
        x0     = [ 5,  0,  2]
        budget = 200
    """

    def test_initial_holdings_no_change_feasible(self, stock_data):
        """
        x=[5,0,2], y=[0,0,0] — keep everything, buy nothing.

        C1: cost = 0 <= 200                        pass
        C3: [0,0,0]*[6,1,3] <= [5,0,2] → all 0    pass
        C4: [5,0,2]*[1,1,1] <= [5,0,2]             pass
        """
        model, x, y = _build(stock_data)
        _set_state(model, x, y, [5, 0, 2], [0, 0, 0])
        assert model.feasible(0)

    def test_buy_one_stock_feasible(self, stock_data):
        """
        x=[5,3,2], y=[0,1,0] — buy 3 shares of B.

        C1: 20*(3-0) = 60 <= 200                   pass
        C3: [0,1,0]*[6,1,3] = [0,1,0] <= [5,3,2]  pass
        C4: [5,3,2]*[1,0,1] = [5,0,2] <= [5,0,2]  pass
        """
        model, x, y = _build(stock_data)
        _set_state(model, x, y, [5, 3, 2], [0, 1, 0])
        assert model.feasible(0)

    def test_buy_all_stocks_feasible(self, stock_data):
        """
        x=[6,1,3], y=[1,1,1] — buy one more of each.

        C1: 10+20+50 = 80 <= 200                     pass
        C3: [1,1,1]*[6,1,3] = [6,1,3] <= [6,1,3]    pass
        C4: [6,1,3]*[0,0,0] = [0,0,0] <= [5,0,2]    pass
        """
        model, x, y = _build(stock_data)
        _set_state(model, x, y, [6, 1, 3], [1, 1, 1])
        assert model.feasible(0)

    def test_sell_some_feasible(self, stock_data):
        """
        x=[3,0,1], y=[0,0,0] — sell some of A and C, buy nothing.

        C1: 10*(3-5)+50*(1-2) = -20-50 = -70 <= 200  pass
        C3: all zeros <= x                            pass
        C4: [3,0,1]*[1,1,1] = [3,0,1] <= [5,0,2]    pass
        """
        model, x, y = _build(stock_data)
        _set_state(model, x, y, [3, 0, 1], [0, 0, 0])
        assert model.feasible(0)

    def test_infeasible_increased_without_buying(self, stock_data):
        """
        x=[5,5,2], y=[0,0,0] — increased B from 0→5 but y_B=0.

        C4: x*(1-y) <= x0 → 5 <= 0 for stock B      FAIL
        """
        model, x, y = _build(stock_data)
        _set_state(model, x, y, [5, 5, 2], [0, 0, 0])
        assert not model.feasible(0)

    def test_infeasible_budget_exceeded(self, stock_data):
        """
        x=[25,10,6], y=[1,1,1] — massive purchase exceeds budget.

        C1: 10*20 + 20*10 + 50*4 = 200+200+200 = 600 > 200  FAIL
        """
        model, x, y = _build(stock_data)
        _set_state(model, x, y, [25, 10, 6], [1, 1, 1])
        assert not model.feasible(0)

    def test_infeasible_buying_not_enough(self, stock_data):
        """
        x=[5,0,2], y=[1,0,0] — y_A=1 but x_A=5 == x0_A, need >= 6.

        C3: y*(x0+1) <= x → 1*(5+1) <= 5 → 6 <= 5   FAIL
        """
        model, x, y = _build(stock_data)
        _set_state(model, x, y, [5, 0, 2], [1, 0, 0])
        assert not model.feasible(0)


class TestStockCountConstraint:
    """
    Tests with the optional constraint 2: sum(y) == k.
    """

    def test_correct_count_feasible(self, stock_data):
        """
        num_stocks=2, y=[1,1,0] → sum=2 == 2.

        x=[6,1,2]: buys A and B, keeps C.
        C1: 10*1+20*1 = 30 <= 200    pass
        C2: 2 == 2                    pass
        C3: [1,1,0]*[6,1,3]=[6,1,0] <= [6,1,2]  pass
        C4: [6,1,2]*[0,0,1]=[0,0,2] <= [5,0,2]  pass
        """
        model, x, y = _build(stock_data, num_stocks=2)
        _set_state(model, x, y, [6, 1, 2], [1, 1, 0])
        assert model.feasible(0)

    def test_wrong_count_infeasible(self, stock_data):
        """
        num_stocks=2 but y=[0,1,0] → sum=1 != 2.
        """
        model, x, y = _build(stock_data, num_stocks=2)
        _set_state(model, x, y, [5, 3, 2], [0, 1, 0])
        assert not model.feasible(0)

    def test_too_many_stocks_infeasible(self, stock_data):
        """
        num_stocks=1 but y=[1,1,1] → sum=3 != 1.
        """
        model, x, y = _build(stock_data, num_stocks=1)
        _set_state(model, x, y, [6, 1, 3], [1, 1, 1])
        assert not model.feasible(0)


# ---------------------------------------------------------------------------
# Multi-state evaluation
# ---------------------------------------------------------------------------

class TestMultipleStates:
    """
    Simulate what happens after the solver returns multiple states:
    the best feasible state should be identifiable.
    """

    def test_best_feasible_among_mixed_states(self, stock_data):
        """
        Inject 3 states: one infeasible, two feasible with different
        objectives. Verify the lower-objective feasible state is
        identifiable.
        """
        model, x, y = _build(stock_data)
        model.states.resize(3)

        # State 0 — infeasible (increased without buying)
        x.set_state(0, np.array([5.0, 5.0, 2.0]))
        y.set_state(0, np.array([0.0, 0.0, 0.0]))

        # State 1 — feasible, high objective (buy lots)
        x.set_state(1, np.array([6.0, 1.0, 3.0]))
        y.set_state(1, np.array([1.0, 1.0, 1.0]))

        # State 2 — feasible, low objective (no change)
        x.set_state(2, np.array([5.0, 0.0, 2.0]))
        y.set_state(2, np.array([0.0, 0.0, 0.0]))

        assert not model.feasible(0)
        assert model.feasible(1)
        assert model.feasible(2)

        obj_1 = float(model.objective.state(1))
        obj_2 = float(model.objective.state(2))
        assert obj_2 < obj_1

        # Replicate the selection logic from print_results
        best_idx = None
        best_obj = float("inf")
        for i in range(model.states.size()):
            if model.feasible(i):
                val = float(model.objective.state(i))
                if val < best_obj:
                    best_obj = val
                    best_idx = i

        assert best_idx == 2
        assert best_obj == pytest.approx(39650.0)
