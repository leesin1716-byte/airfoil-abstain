<!-- 저장소의 첫 화면. 질문, 결과, 한계, 다시 돌리는 법을 5분 안에 읽게 한다. 숫자는 tests/test_readme.py 가 results/요약.json 과 맞춰 본다 -->

# 모르면 멈추는 익형 해석 AI

**질문.** AI가 익형의 항력(CD)과 양력(CL)을 크게 틀릴 조건을, 정답을 보기 전에 알아채고 멈출 수 있는가. 그 멈춤은 「받음각이 크면 멈춘다」는 한 줄 규칙보다 나은가.

**모델.** 익형 모양, 받음각, Re를 넣으면 CD와 CL 두 숫자를 바로 내는 가우시안 과정 회귀다. 유동장은 예측하지 않는다.

**시험.** 공개 자료 AirfRANS의 RANS 해석 1000건을 다섯 묶음(겹, fold)으로 나눴다. 네 묶음으로 배우고 남은 한 묶음을 맞히는 일을 다섯 번 했다(5겹 교차검증). CD가 5% 또는 CL이 0.03 넘게 어긋나면 실패로 셌다. 5%는 AirfRANS 논문이 자주 쓰는 기준이고 0.03은 우리가 정했다. 규칙, 문턱, 실패 기준은 결과를 보기 전에 커밋 `1a7d8b5`에 고정했다.

## 한눈에 보는 답

**첫 실행은 실패했다.** 항력 모델의 맞춤(fitting)이 무너져 답한 784건 중 587건을 틀렸다. 맞춤 방법만 고쳐 다시 돌린 것이 **사후 결과**다. 시험 오차를 보고 고쳤으므로 미리 정한 결과만큼 믿으면 안 된다. 아래 표는 사후 결과다.

| 좋은 결과 (사후) | 나쁜 결과 (사후) |
|---|---|
| 답한 784건 중 틀린 건은 17건, 2.2%다. | 전부 답해도 실패율은 3.6%, 참고 상한은 4.7%다. 기준 5% 안이라 **평균만 보면 멈출 필요가 없었다.** |
| 216건을 멈춰 실패 19건을 막았다. 무작위로 멈추면 7.8건쯤이다. 아래의 겨냥한 13건을 빼면 막은 것은 13건이다. | 멈춘 건 중 197건은 맞았을 것이다. 실수 한 건을 막는 데 해석 11.4건이 든다. 13건을 빼면 15.8건이다. |
| 항력 오차의 중앙값은 0.23%다. | 놓친 17건 중 가장 큰 항력 오차는 32%다. |
| 선행 연구의 실패를 보고 겨냥한 얇은 익형 13건에서는, 실패 6건을 모두 막았다. 앞전 하중 J로 5건, 범위 밖으로 1건이다. | 그 13건을 빼면 J가 **받음각보다 나은 신호라고 확인하지 못했다.** |

![예측 항력과 정답 항력. 답함, 멈춤, 놓침을 모양으로 나눴다](docs/그림/1_예측과_정답.png)

## 규칙과 장부

다음 중 하나면 답하지 않고 이유를 말한다. 정답은 쓰지 않는다.

1. **범위 밖.** 받음각, Re, 두께, 캠버, 캠버 위치 중 하나가 배운 범위를 벗어난다.
2. **앞전 하중 J가 큼.** J = |받음각 - 이상 받음각| ÷ (두께/코드)가 학습 자료의 상위 20%에 든다. 각도는 라디안이다. 얇은 익형은 받음각이 작아도 J가 커진다.
3. **물리에 어긋남.** 예측 항력이 층류 평판의 마찰보다 작다.

이상 받음각(ideal angle of attack)은 얇은 익형 이론에서 앞전에 흡입 봉우리가 생기지 않는 받음각이고 캠버가 정한다. J는 실제로 잰 하중이 아니라 앞전 흡입의 세기를 어림하는 이 저장소의 지표다. 사후 결과에서 J가 205건, 범위 밖이 12건을 멈췄고(1건은 둘 다) 물리 조건에 걸린 건은 없다.

| 1000건의 장부 | 첫 결과 | 사후 결과 | 사후, 겨냥한 13건 제외 (987건) | 사후, 개발에 안 쓴 673건 |
|---|---|---|---|---|
| 답함, 맞음 | 197 | 767 | 764 | 489 |
| 답함, 틀림 (놓침) | 587 | 17 | 17 | 14 |
| 멈춤, 틀렸을 것 (막음) | 175 | 19 | 13 | 18 |
| 멈춤, 맞았을 것 (헛걸음) | 41 | 197 | 193 | 152 |
| 막은 실수 1건당 멈춤 | 1.2 | 11.4 | 15.8 | 9.4 |
| 전부 답하면 실패율 (참고 상한) | 76.2% (78.4%) 깨짐 | 3.6% (4.7%) 지킴 | 3.0% (4.1%) 지킴 | 4.8% (6.3%) 보류 |
| 답한 건의 실패율 (참고 상한) | 74.9% (77.4%) 깨짐 | 2.2% (3.2%) 지킴 | 2.2% (3.2%) 지킴 | 2.8% (4.3%) 지킴 |

상한이 5% 이하면 지킴, 하한이 5%를 넘으면 깨짐, 그 사이는 보류다. 한계는 95% 단측이다. 교차검증은 학습 자료가 서로 겹치므로 참고값으로 읽는다. 모델을 고를 때 쓴 327건을 빼면 「전부 답해도 된다」는 판정은 보류로 바뀐다.

**받음각 규칙과의 비교.** 똑같이 20%를 멈췄을 때 J만 잡은 실패는 7건, 받음각만 잡은 실패는 0건이다. 겨냥한 13건을 빼면 2건 대 0건이라 차이를 확인하지 못했다. 같다는 뜻은 아니다.

모든 판정과 신호 비교는 [docs/결과.md](docs/결과.md)에 있다.

## 첫 실행이 실패한 이유

- **무엇이 틀렸나.** 항력 모델(가우시안 과정)이 다섯 겹 모두에서 학습 자료를 전부 잡음으로 봤다. 항력 오차의 중앙값이 9.72%로, 단순한 2차식 회귀의 2.45%보다 나빴다. 양력은 정상이었다.
- **어떻게 찾았나.** 시험 오차가 개발 때보다 훨씬 큰 것을 보고 의심했다. 원인은 학습 자료의 우도만으로 확인했다. 미리 정해 둔 최적화 시작점 하나가 나쁜 자리에 갇혀 있었다.
- **무엇을 고쳤나.** 두 시작점에서 맞추고 학습 우도가 높은 쪽을 쓴다. 규칙, 문턱, 실패 기준은 그대로다. 첫 결과도 [results/](results/)에 그대로 있다.
- **배운 점.** 첫 결과의 90% 구간은 정답을 89.3% 포함해 멀쩡해 보였다. 그런데 폭이 예측값의 38%라 쓸모가 없었다(사후 3.8%). 단순한 모델보다 나은지 학습 자료 안에서 먼저 확인했다면 돌리는 중에 잡았을 것이다.

## 놓친 사례 (사후 결과)

규칙이 답하게 뒀는데 가장 크게 틀린 3건이다.

| 조건 | 정답 CD | 예측 CD | 오차 |
|---|---|---|---|
| 두께 9.9%, 받음각 -3.3도, Re 2.4백만 | 0.00992 | 0.01313 | +32% |
| 두께 11.8%, 받음각 -1.9도, Re 2.1백만 | 0.00955 | 0.01247 | +31% |
| 두께 12.6%, 받음각 2.8도, Re 5.8백만 | 0.01055 | 0.00902 | -15% |

셋 다 배운 범위 안이고, 흐름이 붙어 있으며, 해석도 잘 수렴했다. 규칙이 위험을 알아채지 못한 경우다.

**왜 틀렸나 (사후 탐색).** 앞전에서 박리해(흐름이 표면에서 떨어져) 항력이 크게 뛴 2건이 학습에 섞인 탓으로 보인다. 새 자료로 확인해야 할 가설이다. 이 2건을 빼고 배우면 나머지 998건의 실패가 34건에서 2건으로 준다. 비슷한 다른 건을 뺀 대조는 34건 그대로다. 다만 이 2건이 틀린 자료라는 근거가 없으므로, 빼는 것은 해결책이 아니다. 박리한 학습 건이 주변의 붙은 흐름까지 틀리게 만드는 현상은 [kbornemann 저장소](https://github.com/kbornemann/airfoil-surrogate/blob/main/REPORT.md)가 신경망(MLP)에서 먼저 보고했다.

놓친 17건 전부는 [docs/놓친사례.md](docs/놓친사례.md)에 있다.

## 무엇을 믿으면 안 되는가

- **실제 비행이나 실험의 정확도.** 정답은 천이가 없는 2차원 비압축 RANS 해석이다. NACA 4자리와 5자리 익형만 다뤘다.
- **새 자료에서의 성적.** 사후 결과를 확인할 독립된 자료가 없다. 규칙도 선행 연구의 실패를 알고 만들었고, 108건은 고정 전에 정답 일부를 봤다([목록](data/seen_before.csv)).
- **배운 범위보다 낮은 Re.** 범위 검사를 끄면 답한 200건 중 60건을 틀렸다. J에는 Re가 없어 이 위험을 못 본다.
- **더 높은 정확도.** 기준을 CD 2%, CL 0.01로 조이면 답한 건의 실패율이 6.2%로 오르고 판정은 보류가 된다.
- **NeuralFoil과의 우열.** 항력 오차의 중앙값은 우리가 작지만(0.23%, 직선으로 보정한 NeuralFoil은 0.98%), **5% 넘게 틀린 건은 우리가 36건, NeuralFoil이 19건으로 우리가 더 많다.** 양력이 0.03 넘게 틀린 건은 우리가 3건, NeuralFoil이 410건이다. 건수는 결과를 본 뒤에 세어 비교했다. NeuralFoil은 다른 해석기(XFOIL)를 배운 모델이다.
- **「J가 가장 좋은 신호」라는 생각.** 같은 20%에서 가우시안 과정의 불확실도는 24건, NeuralFoil과의 차이는 22건, J는 15건을 막았다. 신호 하나만으로 200건을 멈췄을 때의 값이고, 위의 19건은 범위 검사까지 든 규칙 전체의 값이다. 이 비교의 우열 검정은 미리 정하지 않았으므로 탐색적 관찰이다.

## 다시 돌리는 법

Python 3.11에서 확인했다. 원본 10GB는 필요 없다. 설치에 약 1.1GB를 쓴다.

```
python -m venv .venv
.venv\Scripts\activate          # 리눅스와 맥은 source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

한 조건을 묻는다.

```
$ python -m abstain predict --naca 2412 --alpha 4 --re 4e6
예측 제공. CL 0.6504, CD 0.00967
$ python -m abstain predict --naca 4406 --alpha -4.4 --re 4e6
예측 보류. 앞전 하중 지수 J(1.43)가 임계값(1.40)보다 크다. 두께에 비해 받음각이 이상 받음각에서 멀다. 같은 조건의 RANS 해석이 필요하다.
```

후보 목록을 거른다. `후보.csv`에는 `naca, alpha, re` 열이 있어야 한다.

```
python -m abstain screen 후보.csv -o 결과.csv
```

숫자를 확인한다.

```
python -m pytest                            # 1~2분. 이 문서의 숫자도 결과 파일과 맞춰 본다
python scripts/05_figures.py                # 저장된 결과에서 표와 그림을 다시 만든다
python scripts/04_run.py --posthoc 다시     # 1000건을 처음부터 다시 돌린다. 작업 5개로 약 40분
```

마지막 명령은 `results/posthoc_다시/`에 새로 쓰고, 커밋하지 않은 변경이 있으면 멈춘다. 같은 컴퓨터에 새로 복제해 돌렸더니 저장된 사후 결과와 모든 예측이 같았다. 그 뒤 멈춤 이유의 문장을 다듬었으므로, 지금 돌리면 `reason` 열의 글만 다르게 나온다.

화면은 `web/index.html`을 브라우저로 열면 된다. 조건을 바꿔 보고 1000건을 한 건씩 볼 수 있다.

## 자료와 라이선스

- 코드는 [MIT](LICENSE)다.
- 자료는 [ODbL 1.0](data/LICENSE)이다. `data/`, `results/`, `web/data.js`가 여기에 든다.
- Contains information from [AirfRANS](https://airfrans.readthedocs.io/en/latest/), which is made available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).

## 선행

새 방법을 주장하지 않는다. 자세한 비교는 [docs/조사.md](docs/조사.md)에 있다.

- [AirfRANS](https://arxiv.org/abs/2212.07564). 자료의 원논문.
- [kbornemann/airfoil-surrogate](https://github.com/kbornemann/airfoil-surrogate), [uns-haider96/airfrans-surrogate-optimization](https://github.com/uns-haider96/airfrans-surrogate-optimization). 얇은 익형과 음의 받음각에서 크게 틀린다고 먼저 보고했다. 이 저장소의 출발점이다. 직선 추세에 가우시안 과정을 더한 모델과 CL 0.03 실패 기준도 kbornemann 저장소에 먼저 있었다.
- [binggao1230/airfrans-conformal-ood-audit](https://github.com/binggao1230/airfrans-conformal-ood-audit), [NeuroForge](https://arxiv.org/abs/2607.10333). 같은 자료에서 구간과 답변 거부를 다뤘다.
- [NeuralFoil](https://github.com/peterdsharpe/NeuralFoil). 비교 상대.

## AI 사용

코드와 분석, 문서는 Claude(Anthropic)가 작성했다. 저장소 주인은 진행과 자료 내려받기를 승인했다. 기록은 [AI_LOG.md](AI_LOG.md)에 있다.

## English summary

Can a surrogate model for airfoil drag and lift refuse to answer before it is badly wrong? We froze a public abstention rule and the failure criteria, then ran 5-fold cross-validation on 1000 AirfRANS cases. The first run failed: the drag model's fit collapsed, and 587 of 784 answered cases were wrong. After a post-hoc fix to the fitting only, the rule answered 784 cases and missed 17, stopped 19 failures, and stopped 197 cases that would have been right. Answering everything would already have met the 5% average failure target (3.6%, upper bound 4.7%), so on average the rule was not needed. On the 673 cases not used for model selection, this verdict is inconclusive (upper bound 6.3%). We could not confirm that our leading-edge signal J beats a simple angle-of-attack rule once 13 pre-targeted cases are removed. Our model also has more drag errors above 5% than a linearly corrected NeuralFoil (36 vs 19), although its median error is smaller. Ground truth is 2D RANS, not experiment. Code and analysis were written by Claude.
