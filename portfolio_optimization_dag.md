# Portfolio Optimization — Directed Acyclic Graph (DAG)

## Problem Summary

**Objective:**

$$\min \; \alpha \left( \sum_{r=1}^{n} \sum_{s=1}^{n} \sigma_{r,s} \, p_s \, x_s \, p_r \, x_r \right) - \left( \sum_{s=1}^{n} \bar{r}_s \, p_s \, x_s \right)$$

**Constraints:**

1. $\sum_{s=1}^{n} p_s (x_s - x_s^0) \leq B$ — Budget
2. $\sum_{s=1}^{n} y_s = k$ — Stock count
3. $x_s \geq y_s (x_s^0 + 1), \quad \forall s \in \{1, \ldots, n\}$ — Buying lower bound
4. $x_s (1 - y_s) \leq x_s^0, \quad \forall s \in \{1, \ldots, n\}$ — Selling upper bound

| Symbol | Role | Type |
|--------|------|------|
| $p_s$ | Price of stock $s$ | Constant |
| $\bar{r}_s$ | Avg monthly return % for stock $s$ | Constant |
| $\sigma_{r,s}$ | Covariance of returns for stocks $r$, $s$ | Constant |
| $x_s^0$ | Initial holdings of stock $s$ | Constant |
| $\alpha$ | Risk tolerance | Constant |
| $B$ | Budget | Constant |
| $k$ | Number of stocks to purchase | Constant |
| $n$ | Number of available stocks | Constant |
| $x_s$ | Shares of stock $s$ in portfolio | Variable (Integer) |
| $y_s$ | Transaction indicator for stock $s$ | Variable (Binary) |

---

## Combined DAG

The full model as a single DAG. Leaf nodes (bottom) are shared across the objective and all four constraints.  
**Left branch** flows up to **minimize**, **right branches** flow up to **subject to**.

```mermaid
graph BT
    %% ═══════════════════════════════════
    %% LEAVES
    %% ═══════════════════════════════════
    sigma(("σ_r,s")):::const
    alpha(("α")):::const
    rs(("r̄_s")):::const
    ps(("p_s")):::const
    xs(("x_s")):::var
    x0(("x_s⁰")):::const
    ys(("y_s")):::var
    B_val(("B")):::const
    k_val(("k")):::const
    one(("1")):::const

    %% ═══════════════════════════════════
    %% OBJECTIVE (left branch → minimize)
    %% ═══════════════════════════════════

    obj_mul_risk(("·")):::op
    sigma --> obj_mul_risk
    ps --> obj_mul_risk
    xs --> obj_mul_risk

    obj_mul_ret(("·")):::op
    rs --> obj_mul_ret
    ps --> obj_mul_ret
    xs --> obj_mul_ret

    obj_sum_risk(("∑∑")):::op
    obj_mul_risk --> obj_sum_risk

    obj_sum_ret(("∑")):::op
    obj_mul_ret --> obj_sum_ret

    obj_scale(("·")):::op
    alpha --> obj_scale
    obj_sum_risk --> obj_scale

    obj_sub(("−")):::op
    obj_scale --> obj_sub
    obj_sum_ret --> obj_sub

    minimize["minimize"]:::root
    obj_sub --> minimize

    %% ═══════════════════════════════════
    %% CONSTRAINT 1 — Budget
    %% ∑ p_s(x_s − x_s⁰) ≤ B
    %% ═══════════════════════════════════

    c1_sub(("−")):::op
    xs --> c1_sub
    x0 --> c1_sub

    c1_mul(("·")):::op
    ps --> c1_mul
    c1_sub --> c1_mul

    c1_sum(("∑")):::op
    c1_mul --> c1_sum

    c1_leq(("≤")):::op
    c1_sum --> c1_leq
    B_val --> c1_leq

    %% ═══════════════════════════════════
    %% CONSTRAINT 2 — Stock Count
    %% ∑ y_s = k
    %% ═══════════════════════════════════

    c2_sum(("∑")):::op
    ys --> c2_sum

    c2_eq(("=")):::op
    c2_sum --> c2_eq
    k_val --> c2_eq

    %% ═══════════════════════════════════
    %% CONSTRAINT 3 — Buying Lower Bound
    %% x_s ≥ y_s(x_s⁰ + 1)
    %% ═══════════════════════════════════

    c3_add(("+")):::op
    x0 --> c3_add
    one --> c3_add

    c3_mul(("·")):::op
    ys --> c3_mul
    c3_add --> c3_mul

    c3_geq(("≥")):::op
    xs --> c3_geq
    c3_mul --> c3_geq

    %% ═══════════════════════════════════
    %% CONSTRAINT 4 — Selling Upper Bound
    %% x_s(1 − y_s) ≤ x_s⁰
    %% ═══════════════════════════════════

    c4_sub(("−")):::op
    one --> c4_sub
    ys --> c4_sub

    c4_mul(("·")):::op
    xs --> c4_mul
    c4_sub --> c4_mul

    c4_leq(("≤")):::op
    c4_mul --> c4_leq
    x0 --> c4_leq

    %% ═══════════════════════════════════
    %% SUBJECT TO (collects all constraints)
    %% ═══════════════════════════════════

    subject_to["subject to"]:::root
    c1_leq --> subject_to
    c2_eq --> subject_to
    c3_geq --> subject_to
    c4_leq --> subject_to

    %% ═══════════════════════════════════
    %% STYLES
    %% ═══════════════════════════════════
    classDef const fill:#2196F3,stroke:#1565C0,stroke-width:2px,color:#fff
    classDef var fill:#00BCD4,stroke:#00838F,stroke-width:2px,color:#fff
    classDef op fill:#FF9800,stroke:#E65100,stroke-width:2px,color:#fff
    classDef root fill:#fff,stroke:#333,stroke-width:2px,color:#333
```

**Shared leaf nodes and which branches they feed into:**

| Leaf | Type | Used By |
|------|------|---------|
| $p_s$ | Constant | Objective (risk + return), Constraint 1 |
| $x_s$ | Variable | Objective (risk + return), Constraints 1, 3, 4 |
| $x_s^0$ | Constant | Constraints 1, 3, 4 |
| $y_s$ | Variable | Constraints 2, 3, 4 |
| $1$ | Constant | Constraints 3, 4 |
| $\sigma_{r,s}$ | Constant | Objective (risk) |
| $\alpha$ | Constant | Objective (risk scaling) |
| $\bar{r}_s$ | Constant | Objective (return) |
| $B$ | Constant | Constraint 1 |
| $k$ | Constant | Constraint 2 |

---

## Component DAGs

The sections below break each component into its own DAG for detailed reference.

---

## Objective Function DAG

Structure for: $\min \; \alpha \left( \sum_r \sum_s \sigma_{r,s} \, p_s \, x_s \, p_r \, x_r \right) - \left( \sum_s \bar{r}_s \, p_s \, x_s \right)$

```mermaid
graph BT
    %% ── Level 0: Leaves ──
    sigma["σ_r,s"]:::const
    ps1["p_s"]:::const
    xs1["x_s"]:::var
    pr["p_r"]:::const
    xr["x_r"]:::var
    alpha["α"]:::const
    rs["r̄_s"]:::const
    ps2["p_s"]:::const
    xs2["x_s"]:::var

    %% ── Level 1: Element-wise products ──
    mul_risk["*"]:::op
    sigma --> mul_risk
    ps1 --> mul_risk
    xs1 --> mul_risk
    pr --> mul_risk
    xr --> mul_risk

    mul_ret["*"]:::op
    rs --> mul_ret
    ps2 --> mul_ret
    xs2 --> mul_ret

    %% ── Level 2: Summations ──
    sum_risk["∑_r ∑_s"]:::op
    mul_risk --> sum_risk

    sum_ret["∑_s"]:::op
    mul_ret --> sum_ret

    %% ── Level 3: Scale by α ──
    scale["*"]:::op
    alpha --> scale
    sum_risk --> scale

    %% ── Level 4: Subtract return from risk ──
    subtract["−"]:::op
    scale --> subtract
    sum_ret --> subtract

    %% ── Level 5: Minimize ──
    minimize["min"]:::op
    subtract --> minimize

    classDef const fill:#2196F3,stroke:#1565C0,stroke-width:2px,color:#fff,rx:50,ry:50
    classDef var fill:#00BCD4,stroke:#00838F,stroke-width:2px,color:#fff,rx:50,ry:50
    classDef op fill:#FF9800,stroke:#E65100,stroke-width:2px,color:#fff
```

| Level | Operation | Expression Set |
|-------|-----------|----------------|
| **0 — Leaves** | Constants & Variables | $\{\sigma_{r,s},\; p_s,\; x_s,\; p_r,\; x_r,\; \alpha,\; \bar{r}_s\}$ |
| **1 — Multiply** | Element-wise products | $\{\sigma_{r,s} p_s x_s p_r x_r,\; \bar{r}_s p_s x_s\}$ |
| **2 — Sum** | Summation over indices | $\{\sum_r \sum_s \sigma_{r,s} p_s x_s p_r x_r,\; \sum_s \bar{r}_s p_s x_s\}$ |
| **3 — Multiply** | Scale risk by $\alpha$ | $\{\alpha \sum_r \sum_s \sigma_{r,s} p_s x_s p_r x_r\}$ |
| **4 — Subtract** | Risk minus return | $\{\alpha(\sum_r \sum_s \sigma_{r,s} p_s x_s p_r x_r) - \sum_s \bar{r}_s p_s x_s\}$ |
| **5 — Minimize** | Objective | $\min \; \alpha(\sum_r \sum_s \sigma_{r,s} p_s x_s p_r x_r) - \sum_s \bar{r}_s p_s x_s$ |

---

## Constraint 1 — Budget DAG

Structure for: $\sum_{s=1}^{n} p_s (x_s - x_s^0) \leq B$

```mermaid
graph BT
    ps["p_s"]:::const
    xs["x_s"]:::var
    x0["x_s⁰"]:::const
    B["B"]:::const

    sub["−"]:::op
    xs --> sub
    x0 --> sub

    mul["*"]:::op
    ps --> mul
    sub --> mul

    sum["∑_s"]:::op
    mul --> sum

    leq["≤"]:::op
    sum --> leq
    B --> leq

    classDef const fill:#2196F3,stroke:#1565C0,stroke-width:2px,color:#fff,rx:50,ry:50
    classDef var fill:#00BCD4,stroke:#00838F,stroke-width:2px,color:#fff,rx:50,ry:50
    classDef op fill:#FF9800,stroke:#E65100,stroke-width:2px,color:#fff
```

| Level | Operation | Expression Set |
|-------|-----------|----------------|
| **0 — Leaves** | Constants & Variables | $\{p_s,\; x_s,\; x_s^0,\; B\}$ |
| **1 — Subtract** | Change in holdings | $\{x_s - x_s^0\}$ |
| **2 — Multiply** | Cost per stock | $\{p_s(x_s - x_s^0)\}$ |
| **3 — Sum** | Total spend | $\{\sum_s p_s(x_s - x_s^0)\}$ |
| **4 — ≤** | Budget constraint | $\sum_s p_s(x_s - x_s^0) \leq B$ |

---

## Constraint 2 — Stock Count DAG

Structure for: $\sum_{s=1}^{n} y_s = k$

```mermaid
graph BT
    ys["y_s"]:::var
    k["k"]:::const

    sum["∑_s"]:::op
    ys --> sum

    eq["="]:::op
    sum --> eq
    k --> eq

    classDef const fill:#2196F3,stroke:#1565C0,stroke-width:2px,color:#fff,rx:50,ry:50
    classDef var fill:#00BCD4,stroke:#00838F,stroke-width:2px,color:#fff,rx:50,ry:50
    classDef op fill:#FF9800,stroke:#E65100,stroke-width:2px,color:#fff
```

| Level | Operation | Expression Set |
|-------|-----------|----------------|
| **0 — Leaves** | Variable & Constant | $\{y_s,\; k\}$ |
| **1 — Sum** | Total stocks purchased | $\{\sum_s y_s\}$ |
| **2 — =** | Equality constraint | $\sum_s y_s = k$ |

---

## Constraint 3 — Buying Lower-Bound DAG

Structure for: $x_s \geq y_s (x_s^0 + 1), \quad \forall s$

```mermaid
graph BT
    xs["x_s"]:::var
    ys["y_s"]:::var
    x0["x_s⁰"]:::const
    one["1"]:::const

    add["+"]:::op
    x0 --> add
    one --> add

    mul["*"]:::op
    ys --> mul
    add --> mul

    geq["≥"]:::op
    xs --> geq
    mul --> geq

    classDef const fill:#2196F3,stroke:#1565C0,stroke-width:2px,color:#fff,rx:50,ry:50
    classDef var fill:#00BCD4,stroke:#00838F,stroke-width:2px,color:#fff,rx:50,ry:50
    classDef op fill:#FF9800,stroke:#E65100,stroke-width:2px,color:#fff
```

| Level | Operation | Expression Set |
|-------|-----------|----------------|
| **0 — Leaves** | Variables & Constants | $\{x_s,\; y_s,\; x_s^0,\; 1\}$ |
| **1 — Add** | Minimum new position | $\{x_s^0 + 1\}$ |
| **2 — Multiply** | Conditional bound | $\{y_s(x_s^0 + 1)\}$ |
| **3 — ≥** | Lower-bound constraint | $x_s \geq y_s(x_s^0 + 1)$ |

---

## Constraint 4 — Selling Upper-Bound DAG

Structure for: $x_s (1 - y_s) \leq x_s^0, \quad \forall s$

```mermaid
graph BT
    xs["x_s"]:::var
    ys["y_s"]:::var
    one["1"]:::const
    x0["x_s⁰"]:::const

    sub["−"]:::op
    one --> sub
    ys --> sub

    mul["*"]:::op
    xs --> mul
    sub --> mul

    leq["≤"]:::op
    mul --> leq
    x0 --> leq

    classDef const fill:#2196F3,stroke:#1565C0,stroke-width:2px,color:#fff,rx:50,ry:50
    classDef var fill:#00BCD4,stroke:#00838F,stroke-width:2px,color:#fff,rx:50,ry:50
    classDef op fill:#FF9800,stroke:#E65100,stroke-width:2px,color:#fff
```

| Level | Operation | Expression Set |
|-------|-----------|----------------|
| **0 — Leaves** | Variables & Constants | $\{x_s,\; y_s,\; 1,\; x_s^0\}$ |
| **1 — Subtract** | Complement of indicator | $\{1 - y_s\}$ |
| **2 — Multiply** | Conditional holdings | $\{x_s(1 - y_s)\}$ |
| **3 — ≤** | Upper-bound constraint | $x_s(1 - y_s) \leq x_s^0$ |

---

## Legend

```mermaid
graph LR
    C["Constant"]:::const
    V["Variable"]:::var
    O["Operation"]:::op

    classDef const fill:#2196F3,stroke:#1565C0,stroke-width:2px,color:#fff,rx:50,ry:50
    classDef var fill:#00BCD4,stroke:#00838F,stroke-width:2px,color:#fff,rx:50,ry:50
    classDef op fill:#FF9800,stroke:#E65100,stroke-width:2px,color:#fff
```

- **Blue** nodes are **Constants** (known parameters)
- **Teal** nodes are **Variables** (decision variables to optimize)
- **Orange** nodes are **Operations** (mathematical operators)
