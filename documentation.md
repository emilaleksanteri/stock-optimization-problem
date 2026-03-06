# Portfolio Optimization Tool — Full Documentation

This document explains the complete design and implementation of `main.py`: how the
mathematical formulation from the D-Wave training assignment is translated into code,
why every structural choice was made, and how the pieces fit together end-to-end.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Mathematical Formulation](#2-mathematical-formulation)
   - [Parameters and Variables](#21-parameters-and-variables)
   - [Objective Function](#22-objective-function)
   - [Constraints](#23-constraints)
3. [Mapping Math to D-Wave Code](#3-mapping-math-to-d-wave-code)
   - [Why dwave.optimization.Model](#31-why-dwaveoptimizationmodel)
   - [Decision Variables](#32-decision-variables)
   - [Objective — From Double Sum to Matrix Form](#33-objective--from-double-sum-to-matrix-form)
   - [Constraints — Element-wise Symbolic Expressions](#34-constraints--element-wise-symbolic-expressions)
   - [Locking the Model](#35-locking-the-model)
4. [Data Format](#4-data-format)
5. [Program Architecture](#5-program-architecture)
   - [CLI Layer — parse_args](#51-cli-layer--parse_args)
   - [Data Layer — load_data](#52-data-layer--load_data)
   - [Model Layer — build_model](#53-model-layer--build_model)
   - [Solver Layer — solve](#54-solver-layer--solve)
   - [Output Layer — print_results](#55-output-layer--print_results)
   - [Dry-Run Path — print_model_summary](#56-dry-run-path--print_model_summary)
6. [Walkthrough: What Happens When You Run It](#6-walkthrough-what-happens-when-you-run-it)
7. [Design Decisions and Trade-offs](#7-design-decisions-and-trade-offs)

---

## 1. Problem Statement

You hold a portfolio of stocks and have a fixed budget to rebalance it. The goal is to
decide **how many shares of each stock to hold** after rebalancing, minimizing
portfolio risk (measured by covariance of returns) while maximizing expected returns —
subject to budget and transaction-logic constraints.

This is a constrained combinatorial optimization problem because the number of shares
must be an integer, and the decision to buy/not-buy each stock is binary.

---

## 2. Mathematical Formulation

### 2.1 Parameters and Variables

**Parameters** (known constants, provided as input):

| Symbol | Meaning |
|--------|---------|
| $p_s$ | Price of one share of stock $s$ |
| $\bar{r}_s$ | Average monthly return of stock $s$ (as a percentage) |
| $\sigma_{r,s}$ | Covariance between the returns of stocks $r$ and $s$ |
| $x_s^0$ | Number of shares of stock $s$ currently held (before rebalancing) |
| $n$ | Total number of available stocks |
| $\alpha$ | Risk tolerance — controls the trade-off between risk and return |
| $B$ | Budget — maximum additional money to spend |
| $k$ | Number of distinct stocks to purchase (optional) |

**Decision Variables** (what the solver optimizes):

| Symbol | Type | Meaning |
|--------|------|---------|
| $x_s$ | Integer $\geq 0$ | Number of shares of stock $s$ to hold *after* rebalancing |
| $y_s$ | Binary $\in \{0, 1\}$ | 1 if stock $s$ is being purchased (bought more of), 0 otherwise |

### 2.2 Objective Function

$$\min \; \alpha \left( \sum_{r=1}^{n} \sum_{s=1}^{n} \sigma_{r,s} \, p_s \, x_s \, p_r \, x_r \right) \;-\; \left( \sum_{s=1}^{n} \bar{r}_s \, p_s \, x_s \right)$$

This has two competing terms:

**Risk term** — $\alpha \sum_r \sum_s \sigma_{r,s} \, p_s \, x_s \, p_r \, x_r$

This measures the *dollar-weighted portfolio variance*. Each product
$p_s x_s$ is the dollar value invested in stock $s$. The double sum
weights every pair of holdings by their return covariance $\sigma_{r,s}$.
Multiplying by $\alpha$ controls how much the optimizer cares about
minimizing risk.

**Return term** — $\sum_s \bar{r}_s \, p_s \, x_s$

This measures the expected dollar return of the portfolio. Each stock
contributes its average return percentage times its dollar value in
the portfolio. Because we *subtract* this from the risk term and
*minimize* the result, the optimizer is incentivized to *maximize*
returns (subtracting a larger number yields a smaller objective).

The parameter $\alpha$ controls the balance: a large $\alpha$ makes the
optimizer prioritize low-risk portfolios; a small $\alpha$ makes it
chase higher returns even if the portfolio is riskier.

### 2.3 Constraints

**Constraint 1 — Budget:**

$$\sum_{s=1}^{n} p_s \left( x_s - x_s^0 \right) \leq B$$

The total cost of all *additional* shares purchased must not exceed the
budget. The term $x_s - x_s^0$ is the change in holdings for stock $s$:
positive if buying, negative if selling. Selling reduces the sum,
effectively freeing up budget.

**Constraint 2 — Stock count (optional):**

$$\sum_{s=1}^{n} y_s = k$$

Exactly $k$ stocks must be actively purchased (have $y_s = 1$). This
constraint is only added when the user provides `--num-stocks`. When
omitted, the optimizer is free to buy any number of stocks.

**Constraint 3 — Buying lower bound:**

$$x_s \geq y_s \left( x_s^0 + 1 \right), \quad \forall s \in \{1, \ldots, n\}$$

This links the continuous holdings variable $x_s$ to the binary buy
indicator $y_s$. Consider the two cases:

- If $y_s = 1$ (buying stock $s$): the constraint becomes
  $x_s \geq x_s^0 + 1$, meaning you must hold at least one more share
  than you started with.
- If $y_s = 0$ (not buying): the constraint becomes $x_s \geq 0$,
  which is trivially satisfied.

**Constraint 4 — Selling upper bound:**

$$x_s \left( 1 - y_s \right) \leq x_s^0, \quad \forall s \in \{1, \ldots, n\}$$

This is the mirror of constraint 3:

- If $y_s = 0$ (not buying): the constraint becomes $x_s \leq x_s^0$,
  meaning you cannot hold *more* shares than you started with (you kept
  or sold some).
- If $y_s = 1$ (buying): the constraint becomes $0 \leq x_s^0$, which
  is always true since initial holdings are non-negative.

Together, constraints 3 and 4 enforce: **if you are buying a stock you
must buy at least one new share; if you are not buying, you cannot
increase your position.**

---

## 3. Mapping Math to D-Wave Code

### 3.1 Why `dwave.optimization.Model`

D-Wave provides several model types. We use `dwave.optimization.Model` (the
*nonlinear model*) because:

- It supports both **integer** and **binary** decision variables natively.
- It allows building symbolic expressions with standard Python operators
  (`+`, `-`, `*`, `@`, `<=`, `==`, `.sum()`, `.all()`).
- It is the model type accepted by `LeapHybridNLSampler`, D-Wave's
  cloud-based hybrid solver for nonlinear optimization.

The alternative `ConstrainedQuadraticModel` (CQM) could also work but
the assignment specifically targets the Stride Hybrid Solver, which uses
the nonlinear model.

### 3.2 Decision Variables

```python
x = model.integer(n, lower_bound=0, upper_bound=upper_bounds)
y = model.binary(n)
```

- `x` is a 1-D array of $n$ integer symbols, one per stock. The lower
  bound is 0 (you cannot hold negative shares). The upper bound per
  stock is computed as $\lfloor B / p_s \rfloor + x_s^0 + 1$: the
  maximum you could hold if you spent the entire budget on that one
  stock, plus your current holdings, plus one for headroom. This keeps
  the search space tight without being infeasible.

- `y` is a 1-D array of $n$ binary symbols. `y[s] = 1` means stock $s$
  is being actively purchased.

### 3.3 Objective — From Double Sum to Matrix Form

The double-sum risk term can be rewritten in matrix notation. Define
$P = \text{diag}(p)$ (the diagonal matrix of prices). Then:

$$\sum_r \sum_s \sigma_{r,s} \, p_r \, x_r \, p_s \, x_s
\;=\; (P x)^\top \Sigma (P x)
\;=\; x^\top (P^\top \Sigma P) \, x
\;=\; x^\top Q \, x$$

where $Q = \alpha \cdot P^\top \Sigma P$ is a precomputed $n \times n$ matrix
with entries:

$$Q_{r,s} = \alpha \cdot p_r \cdot \sigma_{r,s} \cdot p_s$$

In numpy this is a single line:

```python
Q_np = alpha * np.outer(prices, prices) * cov_matrix
```

`np.outer(prices, prices)` produces the matrix where entry $(r, s)$ is
$p_r \cdot p_s$. Element-wise multiplication with `cov_matrix` and
scalar `alpha` gives $Q$.

The return term is a simple dot product:

$$\sum_s \bar{r}_s \, p_s \, x_s = l^\top x, \quad l_s = \bar{r}_s \, p_s$$

In numpy:

```python
linear_np = avg_returns * prices
```

With $Q$ and $l$ precomputed as numpy arrays, they are registered as
model constants and the objective is built symbolically:

```python
Q = model.constant(Q_np)
lin = model.constant(linear_np)

risk_term = (x * (Q @ x)).sum()
return_term = (lin * x).sum()
model.minimize(risk_term - return_term)
```

**Why `(x * (Q @ x)).sum()` equals $x^\top Q x$:**

1. `Q @ x` performs matrix-vector multiplication: a constant matrix
   $(n \times n)$ times the integer variable vector $(n,)$, producing a
   symbolic vector of length $n$ where element $r$ is
   $\sum_s Q_{r,s} x_s$.

2. `x * (Q @ x)` performs element-wise multiplication of the variable
   vector with the result, giving element $r$ equal to
   $x_r \sum_s Q_{r,s} x_s$.

3. `.sum()` adds all elements:
   $\sum_r x_r \sum_s Q_{r,s} x_s = \sum_r \sum_s Q_{r,s} x_r x_s = x^\top Q x$.

This is the standard trick for expressing a quadratic form using only
matrix-vector multiply, element-wise multiply, and sum — all of which
the D-Wave symbolic engine supports.

### 3.4 Constraints — Element-wise Symbolic Expressions

**Constraint 1 (budget):**

```python
model.add_constraint((p * (x - x0)).sum() <= B_const)
```

- `x - x0` subtracts the constant initial-holdings vector from the
  variable shares vector, giving the per-stock change.
- `p * (...)` multiplies element-wise by prices, giving the per-stock
  dollar cost of the change.
- `.sum()` totals across all stocks.
- `<= B_const` creates a scalar boolean expression.

The result is a single scalar constraint:
$\sum_s p_s (x_s - x_s^0) \leq B$.

**Constraint 2 (stock count):**

```python
model.add_constraint(y.sum() == k)
```

Straightforward: the sum of the binary vector must equal $k$.

**Constraint 3 (buying bound):**

```python
model.add_constraint((y * (x0 + model.constant(1.0)) <= x).all())
```

- `x0 + model.constant(1.0)` broadcasts the scalar 1.0 across the
  $n$-length constant vector, giving $(x_s^0 + 1)$ for each stock.
- `y * (...)` multiplies element-wise by the binary buy indicator.
- `<= x` compares element-wise with the integer variable, producing a
  boolean vector of length $n$.
- `.all()` reduces to a single boolean: True only if *every* element
  satisfies the inequality.

This encodes
$y_s (x_s^0 + 1) \leq x_s \;\; \forall s$, which is equivalent to
$x_s \geq y_s (x_s^0 + 1) \;\; \forall s$.

**Constraint 4 (selling bound):**

```python
model.add_constraint((x * (model.constant(1.0) - y) <= x0).all())
```

Same pattern: `model.constant(1.0) - y` gives $(1 - y_s)$ per stock,
multiplied element-wise by $x$, compared element-wise against $x_0$,
reduced with `.all()`.

### 3.5 Locking the Model

```python
model.lock()
```

After all variables, the objective, and constraints are added, the model
is **locked**. This finalizes the computation graph (the DAG of
symbols). No new symbols can be added after locking. Locking is required
before the model can be submitted to a sampler or before states can be
read.

---

## 4. Data Format

The program reads from two CSV files:

**`stocks.csv`** — one row per stock, three columns:

```
ticker,price,avg_monthly_return
AAPL,175.50,2.1
MSFT,410.20,2.5
...
```

- `ticker` — the stock identifier, used for display and to match
  covariance rows/columns and `--holdings` arguments.
- `price` — current market price per share ($p_s$).
- `avg_monthly_return` — average monthly return as a percentage
  ($\bar{r}_s$). A value of 2.1 means 2.1% per month.

**`covariance_matrix.csv`** — an $n \times n$ symmetric matrix:

```
,AAPL,MSFT,GOOGL,...
AAPL,30.25,18.07,15.58,...
MSFT,18.07,28.09,14.38,...
...
```

The first column is the row index (ticker). Column headers are tickers.
Entry $(r, s)$ is $\sigma_{r,s}$, the covariance of the monthly returns
of stocks $r$ and $s$. The diagonal entries are the return variances.

The covariance matrix must be:
- **Symmetric:** $\sigma_{r,s} = \sigma_{s,r}$.
- **Positive semi-definite:** all eigenvalues $\geq 0$. This is always
  true for a matrix computed from real return data. The sample data
  was constructed from a valid correlation matrix to guarantee this.

Row and column order in the covariance CSV does not need to match
`stocks.csv` — the code reindexes using `cov_df.loc[tickers, tickers]`.

---

## 5. Program Architecture

The program follows a linear pipeline:

```
CLI args ──> load_data ──> build_model ──> solve ──> print_results
                                     └──> print_model_summary (dry-run)
```

Each stage is a pure function (no shared mutable state) except for the
`Model` object which is mutated during `build_model` and `solve`.

### 5.1 CLI Layer — `parse_args`

Uses `argparse` from the standard library. Key design points:

- `--budget` and `--risk-tolerance` are **required**. These are the
  primary user inputs that change every run.
- `--stocks` and `--covariance` default to `stocks.csv` and
  `covariance_matrix.csv` in the current directory, so they can be
  omitted for quick use.
- `--holdings` uses `nargs="*"` so the user can pass zero or more
  `TICKER:SHARES` pairs as space-separated arguments. Stocks not listed
  default to 0 shares held.
- `--num-stocks` is optional. When omitted, constraint 2 is skipped
  entirely.
- `--dry-run` builds the model and prints a detailed summary but does
  not call D-Wave's API.

### 5.2 Data Layer — `load_data`

Responsible for all file I/O and input validation:

1. Reads `stocks.csv` with pandas, extracting the ticker list, price
   array, and return array.
2. Reads `covariance_matrix.csv` with pandas, using the first column as
   the index. Reindexes rows and columns to match the ticker order from
   `stocks.csv` so that all arrays are aligned.
3. Parses the `--holdings` strings by splitting on `:`. Validates that
   each ticker exists in `stocks.csv`. Builds the `initial_holdings`
   numpy array with 0 for any stock not mentioned.

The function returns five aligned arrays that the rest of the program
can use without further I/O.

### 5.3 Model Layer — `build_model`

This is the core of the program. It:

1. **Computes upper bounds** for the integer variable. Each stock gets a
   per-element upper bound of
   $\lfloor B / p_s \rfloor + x_s^0 + 1$. This is the theoretical
   maximum shares you could hold of that stock (spend entire budget on
   it) plus your existing position, plus 1 for rounding safety. Tighter
   bounds help the solver converge faster.

2. **Creates decision variables** `x` (integer) and `y` (binary).

3. **Precomputes derived matrices** as numpy arrays ($Q$ and $l$), then
   registers them as model constants. This is done in numpy rather than
   symbolically because $\alpha$, prices, and covariance are all known
   at model-build time. Precomputing avoids unnecessary symbolic nodes
   in the DAG.

4. **Builds the objective** from symbolic expressions using the
   precomputed constants.

5. **Adds constraints** one by one. Constraint 2 is conditionally added
   based on `num_stocks`.

6. **Locks the model** to finalize the computation graph.

Returns the model and references to `x` and `y` so their states can be
read after solving.

### 5.4 Solver Layer — `solve`

Thin wrapper around `LeapHybridNLSampler`:

```python
sampler = LeapHybridNLSampler()
sampler.sample(model, **kwargs).result()
```

- `LeapHybridNLSampler` connects to D-Wave's Leap cloud service.
  Requires a valid API token configured via `dwave config create` or the
  `DWAVE_API_TOKEN` environment variable.
- `.sample(model)` submits the locked model to the hybrid solver, which
  combines classical and quantum resources.
- `.result()` blocks until the solver finishes and populates
  `model.states` with one or more candidate solutions.
- The optional `time_limit` parameter controls how long the solver runs
  (in seconds). If omitted, the solver uses its default minimum time.

### 5.5 Output Layer — `print_results`

After the solver returns:

1. **Iterates over all returned states** (`model.states.size()`) and
   checks each for feasibility with `model.feasible(i)`.
2. **Selects the best feasible state** — the one with the lowest
   objective value (`model.objective.state(i)`).
3. **Reads the variable values** from that state: `x.state(best_idx)`
   gives a numpy array of optimized share counts, `y.state(best_idx)`
   gives the buy indicators.
4. **Prints a per-stock table** showing initial vs optimized shares,
   the change, whether it was a buy, and the dollar cost.
5. **Prints a summary** with total purchase cost, expected monthly
   return, the raw objective value, and a feasibility confirmation.

If no feasible solution exists among the returned states, the function
prints a warning and returns.

### 5.6 Dry-Run Path — `print_model_summary`

When `--dry-run` is passed, this function replaces the solve+results
path. It prints:

- Decision variable shapes and per-stock bounds.
- All constraint formulas with descriptions.
- The symbolic objective formula.
- State size estimates (total and decision-only).
- The full $Q$ matrix (risk matrix) as a labeled DataFrame.
- The return coefficient vector $l$.
- A per-stock input data table (price, return %, initial holdings,
  upper bound).
- The raw covariance matrix.

This is useful for verifying the model is correct before spending solver
time and API credits.

---

## 6. Walkthrough: What Happens When You Run It

Given the command:

```bash
python main.py --budget 1000 --risk-tolerance 0.5 --holdings AAPL:10 MSFT:5
```

1. **`parse_args`** produces: budget=1000, alpha=0.5,
   holdings=["AAPL:10", "MSFT:5"], num_stocks=None, dry_run=False.

2. **`load_data`** reads `stocks.csv` (5 stocks) and
   `covariance_matrix.csv` (5x5). Parses holdings into
   `[10, 5, 0, 0, 0]`. Returns aligned arrays.

3. **`main`** prints a summary line and calls `build_model`.

4. **`build_model`**:
   - Computes upper bounds: AAPL=16, MSFT=8, GOOGL=8, AMZN=6, NVDA=2.
   - Creates `x` (integer[5]) and `y` (binary[5]).
   - Computes $Q$ as `0.5 * outer(prices, prices) * cov_matrix`, a 5x5
     matrix.
   - Computes $l$ as `avg_returns * prices` = [368.55, 1025.50,
     255.24, 419.29, 3835.80].
   - Sets objective: `minimize((x * (Q @ x)).sum() - (l * x).sum())`.
   - Adds 3 constraints (no stock-count constraint since
     `num_stocks=None`).
   - Locks the model. Returns `(model, x, y)`.

5. **`solve`** creates a `LeapHybridNLSampler`, submits the model,
   blocks until done.

6. **`print_results`** finds the best feasible state, reads `x` and `y`
   values, prints the portfolio table and summary.

---

## 7. Design Decisions and Trade-offs

**Precomputing Q in numpy vs building it symbolically**

The matrix $Q_{r,s} = \alpha \cdot p_r \cdot \sigma_{r,s} \cdot p_s$ is
fully determined by known constants. Building it in numpy and passing it
as a single `model.constant(Q_np)` produces one node in the DAG.
Building it symbolically (e.g. `alpha * p[r] * sigma[r,s] * p[s]`)
would create many intermediate nodes, increasing the DAG size and
potentially slowing the solver. Precomputation is always preferable when
possible.

**Per-element upper bounds on x**

D-Wave's `model.integer()` supports per-element bounds. Using a tight
per-stock upper bound ($\lfloor B/p_s \rfloor + x_s^0 + 1$) rather than
a single global upper bound across all stocks significantly reduces the
search space for the solver. A stock priced at \$852 (NVDA) gets an
upper bound of 2, while a stock at \$141 (GOOGL) gets 8.

**Optional constraint 2**

The stock-count constraint $\sum y_s = k$ is only useful when the
investor has a specific diversification target. Making it optional
(controlled by `--num-stocks`) keeps the model flexible. When omitted,
the optimizer can buy any number of stocks, which often produces better
objective values.

**Using `.all()` for per-stock constraints**

Constraints 3 and 4 must hold for every stock independently. D-Wave's
model does not support adding constraints in a loop (one per stock).
Instead, the element-wise comparison `(lhs <= rhs)` produces a boolean
array of length $n$, and `.all()` reduces it to a single boolean that is
True only when every element satisfies the inequality. This is both
concise and efficient — it creates one constraint node in the DAG
instead of $n$.

**Separating `solve` from `build_model`**

Keeping the solver call in its own function makes testing easier (you
can build and inspect the model without calling D-Wave) and enables the
`--dry-run` flag cleanly.

**Covariance matrix as a separate CSV**

The covariance matrix could be embedded in the stock CSV or computed
from raw return time series. Using a separate precomputed CSV keeps the
data pipeline simple and makes it easy to swap in different covariance
estimates (e.g. shrinkage estimators, exponentially weighted) without
changing the program.

**Return percentage vs fraction**

The `avg_monthly_return` column stores percentages (e.g. 2.1 means
2.1%). In the objective this is used directly — the return coefficient
$l_s = \bar{r}_s \cdot p_s$ has units of "percent-dollars". This does
not affect optimization correctness because the objective is
scale-invariant (a constant factor on the return term just rescales
$\alpha$). In `print_results`, the expected return is divided by 100 to
convert to actual dollar returns for display.
