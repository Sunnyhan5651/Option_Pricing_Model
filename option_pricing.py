"""
옵션 가격결정: 이항트리와 블랙-숄즈-머튼(BSM) 모형

기호
    R = exp(r*dt)              한 기간의 무위험 성장배수
    u = exp(sigma*sqrt(dt))    상승배수,  d = 1/u  하락배수
    q = (R - d) / (u - d)      위험중립 상승확률
    c, p = 유럽형 콜, 풋  /  C, P = 미국형 콜, 풋

행렬 구조: 열 i = 시점(0..N), 행 j = 하락 횟수(0..i)
따라서 노드 (j, i)의 주가는 S0 * u^(i-j) * d^j 이다.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import norm


# ----------------------------------------------------------------------
# 1. 이항 옵션가격결정모형
# ----------------------------------------------------------------------
def tree_parameters(T, r, sigma, N):
    """N기간 트리의 dt, u, d, R, q를 반환한다."""
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    R = np.exp(r * dt)
    if not d < R < u:
        raise ValueError("무차익 조건 d < R < u 를 만족하지 않습니다.")
    q = (R - d) / (u - d)
    return dt, u, d, R, q


def payoff(S, K, kind):
    """콜 또는 풋의 행사가치를 계산한다."""
    return np.maximum(S - K, 0) if kind == "call" else np.maximum(K - S, 0)


def binomial_tree(S0, K, T, r, sigma, N, kind="call", american=False):
    """
    역방향 귀납법으로 옵션 가격을 계산한다.

    반환값
    stock    : (N+1)x(N+1) 주가 행렬     (대각선 아래는 nan)
    value    : (N+1)x(N+1) 옵션가치 행렬 (대각선 아래는 nan)
    exercise : 만기 전 조기행사가 최적인 노드이면 True
    """
    _, u, d, R, q = tree_parameters(T, r, sigma, N)

    stock = np.full((N + 1, N + 1), np.nan)
    for i in range(N + 1):
        j = np.arange(i + 1)
        stock[j, i] = S0 * u ** (i - j) * d ** j

    value = np.full((N + 1, N + 1), np.nan)
    exercise = np.zeros((N + 1, N + 1), dtype=bool)
    value[:, N] = payoff(stock[:, N], K, kind)              # 만기 손익

    for i in range(N - 1, -1, -1):                          # 만기에서 현재로 거슬러 계산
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
# 2. 블랙-숄즈-머튼 모형 (유럽형 옵션, 무배당)
# ----------------------------------------------------------------------
def black_scholes_merton(S0, K, T, r, sigma):
    """콜 가격, 풋 가격, d1, d2를 반환한다."""
    d1 = (np.log(S0 / K) + (r + sigma ** 2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    put = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    return call, put, d1, d2


# ----------------------------------------------------------------------
# 3. 출력 함수
# ----------------------------------------------------------------------
def print_matrix(title, M, exercise=None):
    """상삼각 행렬을 출력한다. '*'는 조기행사가 최적인 노드이다."""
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


def use_korean_font():
    """설치된 한글 글꼴을 찾아 그래프에 적용한다."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic",
                 "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def plot_convergence(call_set, put_set, filename="images/convergence.png"):
    """기간 수 N에 따른 유럽형 옵션의 트리 가격을 BSM 가격과 함께 그린다."""
    use_korean_font()
    steps = np.arange(5, 101)
    panels = [("유럽형 콜 (사례 1)", call_set, "call", 0),
              ("유럽형 풋 (사례 3)", put_set, "put", 1)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, (title, prm, kind, k) in zip(axes, panels):
        tree = [binomial_tree(**{**prm, "N": n}, kind=kind)[1][0, 0] for n in steps]
        bsm = black_scholes_merton(*[prm[x] for x in ("S0", "K", "T", "r", "sigma")])[k]
        ax.plot(steps, tree, color="#257de0", lw=1.3, label="이항트리")
        ax.axhline(bsm, color="#52514e", lw=1.2, ls="--", label=f"BSM = {bsm:.4f}")
        ax.plot(10, tree[5], "o", color="#f47230", ms=6, label=f"N = 10: {tree[5]:.4f}")
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xlabel("기간 수 N", fontsize=8.5)
        ax.set_ylabel("옵션 가격", fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.grid(color="#e1e0d9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=220)
    plt.close(fig)


# ----------------------------------------------------------------------
# 4. 수치 예제
# ----------------------------------------------------------------------
CALL_SET = dict(S0=70, K=60, T=10, r=0.05, sigma=0.2, N=10)      # 사례 1, 2
PUT_SET = dict(S0=100, K=95, T=5, r=0.04, sigma=0.1, N=10)       # 사례 3, 4

CASES = [
    ("사례 1. 유럽형 콜", CALL_SET, "call", False),
    ("사례 2. 미국형 콜", CALL_SET, "call", True),
    ("사례 3. 유럽형 풋", PUT_SET, "put", False),
    ("사례 4. 미국형 풋", PUT_SET, "put", True),
]


def main():
    # --- 이항트리 ---
    for title, prm, kind, american in CASES:
        dt, u, d, R, q = tree_parameters(prm["T"], prm["r"], prm["sigma"], prm["N"])
        stock, value, exercise = binomial_tree(**prm, kind=kind, american=american)
        print("\n" + "=" * 106)
        print(title, prm)
        print(f"dt = {dt:.2f}, u = {u:.6f}, d = {d:.6f}, R = {R:.6f}, q = {q:.6f}")
        print_matrix("주가 트리", stock)
        print_matrix("옵션가치 트리 (* = 조기행사)", value, exercise)
        print(f"\n>> 가격 = {value[0, 0]:.4f}   "
              f"(조기행사 노드: {exercise.sum()}개)")

    # --- 블랙-숄즈-머튼 모형 ---
    print("\n" + "=" * 106)
    print("블랙-숄즈-머튼 모형과 이항트리 비교 (N = 10)")
    for name, prm in (("사례 1, 2 입력값", CALL_SET), ("사례 3, 4 입력값", PUT_SET)):
        S0, K, T, r, sigma, _ = prm.values()
        call, put, d1, d2 = black_scholes_merton(S0, K, T, r, sigma)
        tree_call = binomial_tree(**prm, kind="call")[1][0, 0]
        tree_put = binomial_tree(**prm, kind="put")[1][0, 0]
        print(f"\n{name}: d1 = {d1:.4f}, d2 = {d2:.4f}")
        print(f"  유럽형 콜: BSM {call:.4f}, 트리 {tree_call:.4f}, "
              f"차이 {tree_call - call:+.4f}")
        print(f"  유럽형 풋: BSM {put:.4f}, 트리 {tree_put:.4f}, "
              f"차이 {tree_put - put:+.4f}")
        print(f"  풋-콜 패리티: c - p = {tree_call - tree_put:.4f}, "
              f"S0 - K*exp(-rT) = {S0 - K * np.exp(-r * T):.4f}")

    # --- 트리 가격의 수렴 ---
    print("\n기간 수에 따른 이항트리 가격")
    print("     N   유럽형 콜(사례 1)   유럽형 풋(사례 3)   미국형 풋(사례 4)")
    for n in (10, 20, 50, 100, 500, 1000):
        c = binomial_tree(**{**CALL_SET, "N": n}, kind="call")[1][0, 0]
        p = binomial_tree(**{**PUT_SET, "N": n}, kind="put")[1][0, 0]
        P = binomial_tree(**{**PUT_SET, "N": n}, kind="put", american=True)[1][0, 0]
        print(f"{n:>6}{c:>20.4f}{p:>20.4f}{P:>20.4f}")

    plot_convergence(CALL_SET, PUT_SET)


if __name__ == "__main__":
    main()
