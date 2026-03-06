# main.py
"""
Portfolio optimization CLI tool using D-Wave's Leap Hybrid Solver.

Formulates and solves a constrained portfolio optimization problem
that minimizes risk-adjusted cost while respecting budget and
transaction constraints.

Objective:
    min  α * Σ_r Σ_s σ_{r,s} p_s x_s p_r x_r  −  Σ_s r̄_s p_s x_s

Constraints:
    1. Σ p_s (x_s − x_s⁰) ≤ B          (budget)
    2. Σ y_s = k                         (stock count, optional)
    3. x_s ≥ y_s (x_s⁰ + 1)   ∀s       (buying lower bound)
    4. x_s (1 − y_s) ≤ x_s⁰   ∀s       (selling upper bound)
"""

import argparse
import sys

import numpy as np
import pandas as pd
from dwave.optimization import Model
from dwave.system import LeapHybridNLSampler


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for portfolio optimization.

    :return: Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Portfolio optimization using D-Wave Leap Hybrid Solver",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  python main.py --budget 1000 --risk-tolerance 0.5 "
            "--holdings AAPL:10 MSFT:5"
        ),
    )
    parser.add_argument(
        "--stocks",
        type=str,
        default="stocks.csv",
        help="Path to stocks CSV file (default: stocks.csv)",
    )
    parser.add_argument(
        "--covariance",
        type=str,
        default="covariance_matrix.csv",
        help="Path to covariance matrix CSV file (default: covariance_matrix.csv)",
    )
    parser.add_argument(
        "--budget", "-b",
        type=float,
        required=True,
        help="Spending budget (B)",
    )
    parser.add_argument(
        "--risk-tolerance", "-a",
        type=float,
        required=True,
        help="Risk tolerance parameter (alpha)",
    )
    parser.add_argument(
        "--holdings",
        nargs="*",
        default=[],
        help="Current holdings as TICKER:SHARES pairs (e.g. AAPL:10 MSFT:5)",
    )
    parser.add_argument(
        "--num-stocks", "-k",
        type=int,
        default=None,
        help="Number of stocks to purchase; if omitted the optimizer decides freely",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help="Solver time limit in seconds",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Build and inspect the model without submitting to D-Wave",
    )
    return parser.parse_args()


def load_data(
    stocks_path: str,
    covariance_path: str,
    holdings_args: list[str],
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load stock data, covariance matrix, and parse holdings from CLI args.

    :param stocks_path: Path to the stocks CSV file.
    :param covariance_path: Path to the covariance matrix CSV file.
    :param holdings_args: List of ``TICKER:SHARES`` strings from the CLI.
    :return: Tuple of (tickers, prices, avg_returns, cov_matrix, initial_holdings).
    """
    stocks_df = pd.read_csv(stocks_path)
    tickers = stocks_df["ticker"].tolist()
    prices = stocks_df["price"].values.astype(float)
    avg_returns = stocks_df["avg_monthly_return"].values.astype(float)

    cov_df = pd.read_csv(covariance_path, index_col=0)
    cov_matrix = cov_df.loc[tickers, tickers].values.astype(float)

    holdings_dict: dict[str, int] = {}
    for entry in holdings_args:
        parts = entry.split(":")
        if len(parts) != 2:
            sys.exit(f"Invalid holding format '{entry}'. Expected TICKER:SHARES.")
        ticker, shares = parts[0], int(parts[1])
        if ticker not in tickers:
            sys.exit(f"Ticker '{ticker}' not found in {stocks_path}.")
        holdings_dict[ticker] = shares

    initial_holdings = np.array(
        [holdings_dict.get(t, 0) for t in tickers], dtype=float
    )

    return tickers, prices, avg_returns, cov_matrix, initial_holdings


def build_model(
    prices: np.ndarray,
    avg_returns: np.ndarray,
    cov_matrix: np.ndarray,
    initial_holdings: np.ndarray,
    budget: float,
    alpha: float,
    num_stocks: int | None,
) -> tuple[Model, any, any]:
    """
    Build the D-Wave nonlinear optimization model for portfolio optimization.

    :param prices: Price per share for each stock, shape ``(n,)``.
    :param avg_returns: Average monthly return percentage per stock, shape ``(n,)``.
    :param cov_matrix: Covariance matrix of returns, shape ``(n, n)``.
    :param initial_holdings: Current shares held per stock, shape ``(n,)``.
    :param budget: Maximum additional spending budget.
    :param alpha: Risk-tolerance scalar.
    :param num_stocks: If set, exactly this many stocks must be purchased.
    :return: ``(model, x, y)`` where *x* is the integer shares symbol
             and *y* is the binary buy-indicator symbol.
    """
    n = len(prices)
    model = Model()

    # Per-stock upper bound: current holdings + max affordable with full budget
    upper_bounds = (
        np.floor(budget / prices) + initial_holdings + 1
    ).astype(int).tolist()

    # ── Decision variables ──
    x = model.integer(n, lower_bound=0, upper_bound=upper_bounds)
    y = model.binary(n)

    # ── Constants ──
    p = model.constant(prices)
    r_bar = model.constant(avg_returns)
    sigma = model.constant(cov_matrix)
    x0 = model.constant(initial_holdings)

    # ── Objective ──
    # Quadratic risk matrix: Q[r,s] = α · p[r] · σ[r,s] · p[s]
    Q_np = alpha * np.outer(prices, prices) * cov_matrix
    Q = model.constant(Q_np)

    # Linear return coefficients: l[s] = r̄[s] · p[s]
    linear_np = avg_returns * prices
    lin = model.constant(linear_np)

    # Objective = x^T Q x  −  l^T x
    #           = α·(p⊙x)^T Σ (p⊙x)  −  Σ r̄_s p_s x_s
    risk_term = (x * (Q @ x)).sum()
    return_term = (lin * x).sum()
    model.minimize(risk_term - return_term)

    # ── Constraint 1: Budget ──
    # Σ p_s (x_s − x_s⁰) ≤ B
    B_const = model.constant(budget)
    model.add_constraint((p * (x - x0)).sum() <= B_const)

    # ── Constraint 2: Stock count (optional) ──
    # Σ y_s = k
    if num_stocks is not None:
        k = model.constant(float(num_stocks))
        model.add_constraint(y.sum() == k)

    # ── Constraint 3: Buying lower bound ──
    # x_s ≥ y_s (x_s⁰ + 1)   ⟹   y_s·(x_s⁰ + 1) ≤ x_s
    model.add_constraint((y * (x0 + model.constant(1.0)) <= x).all())

    # ── Constraint 4: Selling upper bound ──
    # x_s (1 − y_s) ≤ x_s⁰
    model.add_constraint((x * (model.constant(1.0) - y) <= x0).all())

    model.lock()
    return model, x, y


def print_model_summary(
    model: Model,
    x,
    y,
    tickers: list[str],
    prices: np.ndarray,
    avg_returns: np.ndarray,
    cov_matrix: np.ndarray,
    initial_holdings: np.ndarray,
    budget: float,
    alpha: float,
    num_stocks: int | None,
) -> None:
    """
    Print a detailed summary of the model for dry-run inspection.

    :param model: The locked D-Wave optimization model.
    :param x: Integer shares decision symbol.
    :param y: Binary buy-indicator decision symbol.
    :param tickers: List of stock ticker strings.
    :param prices: Price per share array.
    :param avg_returns: Average monthly return percentage array.
    :param cov_matrix: Covariance matrix of returns.
    :param initial_holdings: Initial shares held array.
    :param budget: Spending budget.
    :param alpha: Risk tolerance.
    :param num_stocks: Number of stocks to purchase, or None.
    """
    n = len(tickers)
    upper_bounds = (
        np.floor(budget / prices) + initial_holdings + 1
    ).astype(int)

    print("=" * 60)
    print("DRY RUN — Model Summary (no solver call)")
    print("=" * 60)

    print(f"\nDecision variables : {model.num_decisions()}")
    print(f"  x (shares)       : integer[{n}], bounds [0, {upper_bounds.tolist()}]")
    print(f"  y (buy indicator) : binary[{n}]")

    print(f"\nConstraints        : {model.num_constraints()}")
    constraint_descs = [
        "Σ p_s(x_s − x_s⁰) ≤ B                   (budget)",
        "x_s ≥ y_s(x_s⁰ + 1)  ∀s                  (buying lower bound)",
        "x_s(1 − y_s) ≤ x_s⁰  ∀s                  (selling upper bound)",
    ]
    if num_stocks is not None:
        constraint_descs.insert(1, f"Σ y_s = {num_stocks}                            (stock count)")
    for i, desc in enumerate(constraint_descs, 1):
        print(f"  {i}. {desc}")

    print(f"\nObjective          : min α·(p⊙x)ᵀΣ(p⊙x) − r̄ᵀ(p⊙x)")

    print(f"\nState sizes:")
    print(f"  Total state      : {model.state_size()} bytes")
    print(f"  Decision state   : {model.decision_state_size()} bytes")

    Q_np = alpha * np.outer(prices, prices) * cov_matrix
    linear_np = avg_returns * prices

    print(f"\nRisk matrix Q (α·diag(p)·Σ·diag(p)), shape {Q_np.shape}:")
    q_df = pd.DataFrame(Q_np, index=tickers, columns=tickers)
    print(q_df.to_string())

    print(f"\nReturn coefficients (r̄⊙p):")
    for t, v in zip(tickers, linear_np):
        print(f"  {t:<6} {v:>10.2f}")

    print(f"\nPer-stock input data:")
    hdr = f"  {'Ticker':<8} {'Price':>8} {'Ret%':>6} {'x⁰':>6} {'UB':>6}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for i, t in enumerate(tickers):
        print(
            f"  {t:<8} {prices[i]:>8.2f} {avg_returns[i]:>6.2f} "
            f"{int(initial_holdings[i]):>6} {upper_bounds[i]:>6}"
        )

    print(f"\nCovariance matrix Σ, shape {cov_matrix.shape}:")
    cov_df = pd.DataFrame(cov_matrix, index=tickers, columns=tickers)
    print(cov_df.to_string())

    print("\n" + "=" * 60)
    print("Model is ready. Re-run without --dry-run to submit to D-Wave.")
    print("=" * 60)


def solve(model: Model, time_limit: float | None) -> None:
    """
    Submit the model to the D-Wave Leap Hybrid NL Sampler.

    Results are written into ``model.states`` in-place.

    :param model: A locked D-Wave optimization model.
    :param time_limit: Optional solver time limit in seconds.
    """
    sampler = LeapHybridNLSampler()
    kwargs: dict = {}
    if time_limit is not None:
        kwargs["time_limit"] = time_limit

    print("Submitting to D-Wave Leap Hybrid Solver...")
    sampler.sample(model, **kwargs).result()
    print(f"Solver finished — {model.states.size()} state(s) returned.\n")


def print_results(
    model: Model,
    x,
    y,
    tickers: list[str],
    prices: np.ndarray,
    avg_returns: np.ndarray,
    initial_holdings: np.ndarray,
) -> None:
    """
    Find the best feasible state and display the optimized portfolio.

    :param model: Solved D-Wave model with populated states.
    :param x: Integer shares decision symbol.
    :param y: Binary buy-indicator decision symbol.
    :param tickers: List of stock ticker strings.
    :param prices: Price per share array.
    :param avg_returns: Average monthly return percentage array.
    :param initial_holdings: Initial shares held array.
    """
    best_idx = None
    best_obj = float("inf")

    for i in range(model.states.size()):
        if model.feasible(i):
            obj_val = model.objective.state(i)
            if obj_val < best_obj:
                best_obj = obj_val
                best_idx = i

    if best_idx is None:
        print("No feasible solution found.")
        return

    x_vals = x.state(best_idx)
    y_vals = y.state(best_idx)

    header = (
        f"{'Ticker':<8} {'Initial':>8} {'Optimized':>10} "
        f"{'Change':>8} {'Buy?':>6} {'Cost':>12}"
    )
    print("Portfolio Optimization Results")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    total_cost = 0.0
    total_return = 0.0

    for i, ticker in enumerate(tickers):
        x_init = int(initial_holdings[i])
        x_opt = int(x_vals[i])
        change = x_opt - x_init
        buying = "Yes" if y_vals[i] > 0.5 else "No"
        cost = prices[i] * change
        if change > 0:
            total_cost += cost
        exp_return = avg_returns[i] / 100.0 * prices[i] * x_opt
        total_return += exp_return

        print(
            f"{ticker:<8} {x_init:>8} {x_opt:>10} {change:>+8} "
            f"{buying:>6} ${cost:>11.2f}"
        )

    print("-" * len(header))
    print(f"  Total purchase cost : ${total_cost:,.2f}")
    print(f"  Expected monthly ret: ${total_return:,.2f}")
    print(f"  Objective value     : {best_obj:.4f}")
    print(f"  Feasible            : {model.feasible(best_idx)}")


def main() -> None:
    """
    Entry point: parse CLI args, load data, build model, solve, and display results.
    """
    args = parse_args()

    tickers, prices, avg_returns, cov_matrix, initial_holdings = load_data(
        args.stocks, args.covariance, args.holdings
    )

    print(f"Loaded {len(tickers)} stocks: {', '.join(tickers)}")
    print(f"Budget          : ${args.budget:,.2f}")
    print(f"Risk tolerance α: {args.risk_tolerance}")
    if args.num_stocks is not None:
        print(f"Stocks to buy k : {args.num_stocks}")
    print()

    model, x, y = build_model(
        prices=prices,
        avg_returns=avg_returns,
        cov_matrix=cov_matrix,
        initial_holdings=initial_holdings,
        budget=args.budget,
        alpha=args.risk_tolerance,
        num_stocks=args.num_stocks,
    )

    if args.dry_run:
        print_model_summary(
            model, x, y, tickers, prices, avg_returns,
            cov_matrix, initial_holdings, args.budget,
            args.risk_tolerance, args.num_stocks,
        )
        return

    solve(model, args.time_limit)
    print_results(model, x, y, tickers, prices, avg_returns, initial_holdings)


if __name__ == "__main__":
    main()
