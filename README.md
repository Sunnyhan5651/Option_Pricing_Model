# 옵션 가격결정 모형 (Option Pricing Model)

Cox–Ross–Rubinstein(CRR) 이항트리와 블랙–숄즈–머튼(BSM) 모형으로 유럽형·미국형 옵션의 가격을 계산하는 Python 프로젝트입니다.

주가와 옵션가치의 트리를 행렬로 만들고, 조기행사가 최적인 노드를 찾고, 이항트리 가격이 BSM 가격으로 수렴하는 과정을 확인합니다.

## 주요 기능

- **이항트리**: 유럽형·미국형 콜과 풋을 원하는 기간 수로 계산
- **조기행사 노드**: 미국형 옵션에서 보유보다 행사가 유리한 노드를 모두 표시
- **BSM 공식**: 유럽형 콜과 풋의 가격 계산
- **검증**: 풋–콜 패리티와 기간 수에 따른 수렴 확인

## 결과

기간 수는 모두 $N = 10$이고, 배당은 없다고 가정했습니다.

| 사례 | 옵션 | $S_0$ | $K$ | $T$ | $r$ | $\sigma$ | 이항트리 | BSM | 조기행사 노드 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 유럽형 콜 | 70 | 60 | 10 | 0.05 | 0.2 | **36.0580** | 36.0200 | – |
| 2 | 미국형 콜 | 70 | 60 | 10 | 0.05 | 0.2 | **36.0580** | – | 0 |
| 3 | 유럽형 풋 | 100 | 95 | 5 | 0.04 | 0.1 | **1.2848** | 1.2854 | – |
| 4 | 미국형 풋 | 100 | 95 | 5 | 0.04 | 0.1 | **2.1805** | – | 20 |

**결과 해석**

- **미국형 콜과 유럽형 콜의 가격이 같습니다.** 배당이 없으면 조기행사는 행사가격을 먼저 내는 것일 뿐이라 최적이 될 수 없습니다.
- **미국형 풋은 유럽형 풋보다 0.8957 비쌉니다.** 깊은 내가격에서는 기다리는 것보다 행사가격을 지금 받는 편이 유리합니다.
- **이항트리 가격은 BSM으로 수렴하지만 매끄럽지는 않습니다.** $N$이 커지는 동안 BSM 가격 주변에서 진동합니다.

![기간 수에 따른 이항트리 가격의 수렴](images/convergence.png)

## 계산 방법

한 기간의 길이는 $\Delta t = T/N$ 이고, 트리 모수는 다음과 같습니다.

$$u = e^{\sigma\sqrt{\Delta t}}, \qquad d = \frac{1}{u}, \qquad R = e^{r\Delta t}, \qquad q = \frac{R-d}{u-d}$$

여기서 $q$ 는 위험중립 상승확률입니다. 옵션가치는 만기 손익에서 시작해 역방향으로 계산합니다.

$$V_{j,i} = \frac{1}{R}\left[q V_{j,i+1} + (1-q) V_{j+1,i+1}\right]$$

미국형 옵션은 각 노드에서 이 보유가치와 행사가치 중 큰 값을 씁니다.

비교에 쓴 BSM 공식은 다음과 같습니다.

$$c = S_0N(d_1) - Ke^{-rT}N(d_2), \qquad p = Ke^{-rT}N(-d_2) - S_0N(-d_1)$$

$$d_1 = \frac{\ln(S_0/K) + (r+\sigma^2/2)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

## 실행 방법

```bash
git clone https://github.com/Sunnyhan5651/Option_Pricing_Model.git
cd Option_Pricing_Model
pip install -r requirements.txt
python option_pricing.py
```

실행하면 모든 트리와 가격이 출력되고, 수렴 그래프가 `images/convergence.png`에 저장됩니다.

다른 옵션의 가격은 이렇게 계산할 수 있습니다.

```python
from option_pricing import binomial_tree, black_scholes_merton

stock, value, exercise = binomial_tree(
    S0=100, K=95, T=5, r=0.04, sigma=0.1, N=10, kind="put", american=True
)
print(value[0, 0])       # 현재 옵션 가격: 2.1805 (반올림)
print(exercise.sum())    # 조기행사 노드 수: 20

call, put, d1, d2 = black_scholes_merton(S0=100, K=95, T=5, r=0.04, sigma=0.1)
```

각 행렬에서 열 `i`는 시점, 행 `j`는 하락 횟수입니다.

## 폴더 구조

```
├── option_pricing.py                  # 모형, 출력 함수, 네 가지 사례
├── requirements.txt                   # 필요한 패키지
├── images/convergence.png             # 기간 수에 따른 가격과 BSM 비교
├── results/output.txt                 # 전체 실행 결과
└── report/Option_Pricing_Report.pdf   # 수식, 가치 트리, 분석 보고서
```

## 한계

- 변동성과 이자율이 일정하다고 가정하며, 배당은 반영하지 않습니다.
- 10기간 트리는 미국형 풋을 계산하기에 거칩니다. $N = 1000$ 에서 가격이 2.2482이므로, 10기간 가격은 약 3% 낮습니다.
- 입력값은 예시이며 시장 데이터로 보정하지 않았습니다.

## 참고문헌

- Black, F., and Scholes, M. (1973). The pricing of options and corporate liabilities. *Journal of Political Economy*, 81(3), 637–654.
- Cox, J. C., Ross, S. A., and Rubinstein, M. (1979). Option pricing: A simplified approach. *Journal of Financial Economics*, 7(3), 229–263.
- Merton, R. C. (1973). Theory of rational option pricing. *Bell Journal of Economics and Management Science*, 4(1), 141–183.
