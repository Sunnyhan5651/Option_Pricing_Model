# Option Pricing Model

European and American option pricing in Python, using Cox–Ross–Rubinstein (CRR) binomial trees and the Black–Scholes–Merton (BSM) model.

This project builds the full price and value trees as matrices, finds the nodes where early exercise is optimal, and checks how the tree price converges to the closed-form BSM price.

## Features

- **Binomial tree** for calls and puts, European and American, with any number of periods
- **Early-exercise map** that marks every node where exercising an American option beats holding it
- **BSM closed-form prices** for European calls and puts
- **Checks** of put–call parity and of convergence as the number of periods grows

## Results

All trees use $N = 10$ periods and assume no dividends.

| Case | Option | $S_0$ | $K$ | $T$ | $r$ | $\sigma$ | Binomial tree | BSM | Early-exercise nodes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | European call | 70 | 60 | 10 | 0.05 | 0.2 | **36.0580** | 36.0200 | – |
| 2 | American call | 70 | 60 | 10 | 0.05 | 0.2 | **36.0580** | – | 0 |
| 3 | European put | 100 | 95 | 5 | 0.04 | 0.1 | **1.2848** | 1.2854 | – |
| 4 | American put | 100 | 95 | 5 | 0.04 | 0.1 | **2.1805** | – | 20 |

**What the numbers show**

- **The American call equals the European call.** Without dividends, exercising early only means paying the strike sooner, so it is never optimal.
- **The American put is worth 0.8957 more than the European put.** Deep in the money, receiving the strike now is worth more than waiting.
- **The tree converges to BSM, but not smoothly.** The price oscillates around the BSM value as $N$ increases.

![Binomial tree prices converging to the BSM price](images/convergence.png)

## Method

Each period has length $\Delta t = T/N$. The tree parameters are

$$u = e^{\sigma\sqrt{\Delta t}}, \qquad d = \frac{1}{u}, \qquad R = e^{r\Delta t}, \qquad q = \frac{R-d}{u-d}$$

where $q$ is the risk-neutral probability of an up move. Option values are found by backward induction from the payoff at maturity:

$$V_{j,i} = \frac{1}{R}\left[q\,V_{j,i+1} + (1-q)\,V_{j+1,i+1}\right]$$

For an American option, each node takes the larger of this holding value and the exercise value.

The BSM prices used for comparison are

$$c = S_0N(d_1) - Ke^{-rT}N(d_2), \qquad p = Ke^{-rT}N(-d_2) - S_0N(-d_1)$$

$$d_1 = \frac{\ln(S_0/K) + (r+\sigma^2/2)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

## Getting started

```bash
git clone https://github.com/Sunnyhan5651/Option_Pricing_Model.git
cd Option_Pricing_Model
pip install -r requirements.txt
python option_pricing.py
```

The script prints every tree and price, and saves the convergence chart to `images/convergence.png`.

To price your own option:

```python
from option_pricing import binomial_tree, black_scholes_merton

stock, value, exercise = binomial_tree(
    S0=100, K=95, T=5, r=0.04, sigma=0.1, N=10, kind="put", american=True
)
print(value[0, 0])       # option price today: 2.1805
print(exercise.sum())    # number of early-exercise nodes: 20

call, put, d1, d2 = black_scholes_merton(S0=100, K=95, T=5, r=0.04, sigma=0.1)
```

In each matrix, column `i` is the time step and row `j` is the number of down moves.

## Project structure

```
├── option_pricing.py                  # Models, output helpers and the four cases
├── requirements.txt
├── images/convergence.png             # Tree price against N, compared with BSM
├── results/output.txt                 # Full program output
└── report/Option_Pricing_Report.pdf   # Derivations, value trees and analysis
```

## Limitations

- Volatility and the interest rate are constant, and dividends are not modelled.
- The 10-period tree is coarse for the American put: with $N = 1000$ the price is 2.2482, so the 10-period price is about 3% too low.
- The inputs are illustrative and are not calibrated to market data.

## References

- Black, F., and Scholes, M. (1973). The pricing of options and corporate liabilities. *Journal of Political Economy*, 81(3), 637–654.
- Cox, J. C., Ross, S. A., and Rubinstein, M. (1979). Option pricing: A simplified approach. *Journal of Financial Economics*, 7(3), 229–263.
- Merton, R. C. (1973). Theory of rational option pricing. *Bell Journal of Economics and Management Science*, 4(1), 141–183.
