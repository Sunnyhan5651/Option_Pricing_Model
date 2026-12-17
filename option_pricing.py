"""
Option Pricing: Binomial Trees and the Black-Scholes-Merton Model

Notation:
    R = exp(r*dt)              risk-free growth factor for one period
    u = exp(sigma*sqrt(dt))    up factor,   d = 1/u  down factor
    q = (R - d) / (u - d)      risk-neutral probability of an up move
    c, p = European call, put  /  C, P = American call, put

Matrix layout: column i = time step (0..N), row j = number of down moves (0..i),
so the stock price at node (j, i) is S0 * u^(i-j) * d^j.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


# ----------------------------------------------------------------------
# 1. Binomial option pricing model
# ----------------------------------------------------------------------
def tree_parameters(T, r, sigma, N):
    """Return dt, u, d, R, q of an N-period tree."""
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    R = np.exp(r * dt)
    if not d < R < u:
        raise ValueError("No-arbitrage condition d < R < u is violated.")
    q = (R - d) / (u - d)
    return dt, u, d, R, q


def payoff(S, K, kind):
    """Exercise value of a call or a put."""
    return np.maximum(S - K, 0) if kind == "call" else np.maximum(K - S, 0)


def binomial_tree(S0, K, T, r, sigma, N, kind="call", american=False):
    """
    Price an option by backward induction.

    Returns
    stock    : (N+1)x(N+1) matrix of stock prices  (nan below the diagonal)
    value    : (N+1)x(N+1) matrix of option values (nan below the diagonal)
    exercise : True where early exercise (before maturity) is optimal
    """
    _, u, d, R, q = tree_parameters(T, r, sigma, N)

    stock = np.full((N + 1, N + 1), np.nan)
    for i in range(N + 1):
        j = np.arange(i + 1)
        stock[j, i] = S0 * u ** (i - j) * d ** j

    value = np.full((N + 1, N + 1), np.nan)
    exercise = np.zeros((N + 1, N + 1), dtype=bool)
    value[:, N] = payoff(stock[:, N], K, kind)              # payoff at maturity

    for i in range(N - 1, -1, -1):                          # move backward in time
        j = np.arange(i + 1)
        hold = (q * value[j, i + 1] + (1 - q) * value[j + 1, i + 1]) / R
        if american:
            early = payoff(stock[j, i], K, kind)
            exercise[j, i] = early > hold + 1e-12
            value[j, i] = np.maximum(hold, early)
        else:
            value[j, i] = hold
    return stock, value, exercise


# ----------------------------------------------------------------------
# 2. Black-Scholes-Merton model (European options, no dividends)
# ----------------------------------------------------------------------
def black_scholes_merton(S0, K, T, r, sigma):
    """Return the call price, the put price, d1 and d2."""
    d1 = (np.log(S0 / K) + (r + sigma ** 2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    put = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    return call, put, d1, d2


# ----------------------------------------------------------------------
# 3. Output helpers
# ----------------------------------------------------------------------
def print_matrix(title, M, exercise=None):
    """Print an upper-triangular matrix; '*' marks optimal early exercise."""
    n = M.shape[0]
    print(f"\n{title}")
    print("  j\\i" + "".join(f"{i:>9d}" for i in range(n)))
    for j in range(n):
        row = f"{j:>5d}"
        for i in range(n):
            if i < j:
                row += " " * 9
            else:
                mark = "*" if exercise is not None and exercise[j, i] else " "
                row += f"{M[j, i]:>8.2f}{mark}"
        print(row)


def plot_convergence(call_set, put_set, filename="images/convergence.png"):
    """Plot European tree prices against N together with the BSM prices."""
    steps = np.arange(5, 101)
    panels = [("European call (Case 1)", call_set, "call", 0),
              ("European put (Case 3)", put_set, "put", 1)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, (title, prm, kind, k) in zip(axes, panels):
        tree = [binomial_tree(**{**prm, "N": n}, kind=kind)[1][0, 0] for n in steps]
        bsm = black_scholes_merton(*[prm[x] for x in ("S0", "K", "T", "r", "sigma")])[k]
        ax.plot(steps, tree, color="#257de0", lw=1.3, label="Binomial tree")
        ax.axhline(bsm, color="#52514e", lw=1.2, ls="--", label=f"BSM = {bsm:.4f}")
        ax.plot(10, tree[5], "o", color="#f47230", ms=6, label=f"N = 10: {tree[5]:.4f}")
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xlabel("Number of periods N", fontsize=8.5)
        ax.set_ylabel("Option price", fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.grid(color="#e1e0d9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=220)
    plt.close(fig)


# ----------------------------------------------------------------------
# 4. Numerical examples
# ----------------------------------------------------------------------
CALL_SET = dict(S0=70, K=60, T=10, r=0.05, sigma=0.2, N=10)      # Cases 1, 2
PUT_SET = dict(S0=100, K=95, T=5, r=0.04, sigma=0.1, N=10)       # Cases 3, 4

CASES = [
    ("Case 1. European call", CALL_SET, "call", False),
    ("Case 2. American call", CALL_SET, "call", True),
    ("Case 3. European put", PUT_SET, "put", False),
    ("Case 4. American put", PUT_SET, "put", True),
]


def main():
    # --- Binomial trees ---
    for title, prm, kind, american in CASES:
        dt, u, d, R, q = tree_parameters(prm["T"], prm["r"], prm["sigma"], prm["N"])
        stock, value, exercise = binomial_tree(**prm, kind=kind, american=american)
        print("\n" + "=" * 106)
        print(title, prm)
        print(f"dt = {dt:.2f}, u = {u:.6f}, d = {d:.6f}, R = {R:.6f}, q = {q:.6f}")
        print_matrix("Stock price tree", stock)
        print_matrix("Option value tree (* = early exercise)", value, exercise)
        print(f"\n>> Price = {value[0, 0]:.4f}   "
              f"(early-exercise nodes: {exercise.sum()})")

    # --- Black-Scholes-Merton model ---
    print("\n" + "=" * 106)
    print("Black-Scholes-Merton model versus binomial tree (N = 10)")
    for name, prm in (("Call set", CALL_SET), ("Put set", PUT_SET)):
        S0, K, T, r, sigma, _ = prm.values()
        call, put, d1, d2 = black_scholes_merton(S0, K, T, r, sigma)
        tree_call = binomial_tree(**prm, kind="call")[1][0, 0]
        tree_put = binomial_tree(**prm, kind="put")[1][0, 0]
        print(f"\n{name}: d1 = {d1:.4f}, d2 = {d2:.4f}")
        print(f"  European call: BSM {call:.4f}, tree {tree_call:.4f}, "
              f"difference {tree_call - call:+.4f}")
        print(f"  European put : BSM {put:.4f}, tree {tree_put:.4f}, "
              f"difference {tree_put - put:+.4f}")
        print(f"  Put-call parity: c - p = {tree_call - tree_put:.4f}, "
              f"S0 - K*exp(-rT) = {S0 - K * np.exp(-r * T):.4f}")

    # --- Convergence of the tree ---
    print("\nConvergence of the binomial tree")
    print(f"{'N':>6}{'Eur. call (Case 1)':>19}{'Eur. put (Case 3)':>19}{'Am. put (Case 4)':>19}")
    for n in (10, 20, 50, 100, 500, 1000):
        c = binomial_tree(**{**CALL_SET, "N": n}, kind="call")[1][0, 0]
        p = binomial_tree(**{**PUT_SET, "N": n}, kind="put")[1][0, 0]
        P = binomial_tree(**{**PUT_SET, "N": n}, kind="put", american=True)[1][0, 0]
        print(f"{n:>6}{c:>19.4f}{p:>19.4f}{P:>19.4f}")

    plot_convergence(CALL_SET, PUT_SET)


if __name__ == "__main__":
    main()
