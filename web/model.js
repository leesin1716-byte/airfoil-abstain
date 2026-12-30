// 익형 특징, 저장한 모델의 예측, 멈춤 규칙. src/abstain 의 shape.py, fitted.py, rule.py 와 같은 식이다
"use strict";

var AbstainModel = (function () {
  const STEPS = 2000; // 중점 적분 칸 수. shape.py 와 같다
  const DEG = 180 / Math.PI;

  // 4자리 캠버선의 높이와 기울기. m, p 는 이름의 첫째, 둘째 숫자다
  function camberLine(m, p, x) {
    if (m === 0) return [0, 0];
    m /= 100;
    p /= 10;
    const c = x < p ? m / (p * p) : m / ((1 - p) * (1 - p));
    return [m - c * (x - p) * (x - p), 2 * c * (p - x)];
  }

  // 표면 좌표 목록. 윗면 뒷전에서 앞전을 돌아 아랫면 뒷전으로 간다
  function outline(m, p, t, n = 80) {
    const upper = [], lower = [];
    for (let i = 0; i <= n; i++) {
      const x = (1 - Math.cos(Math.PI * i / n)) / 2;
      const [z, slope] = camberLine(m, p, x);
      const half = 0.05 * t * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4);
      const a = Math.atan(slope);
      upper.push([x - half * Math.sin(a), z + half * Math.cos(a)]);
      lower.push([x + half * Math.sin(a), z - half * Math.cos(a)]);
    }
    return upper.reverse().concat(lower.slice(1));
  }

  function features(m, p, t, alpha, re) {
    let slopeSum = 0, liftSum = 0;
    for (let i = 0; i < STEPS; i++) {
      const c = Math.cos((i + 0.5) * Math.PI / STEPS);
      const slope = camberLine(m, p, (1 - c) / 2)[1];
      slopeSum += slope;
      liftSum += slope * (c - 1);
    }
    return {
      alpha, ln_re: Math.log(re), t: t / 100, camber: m / 100, camber_x: m ? p / 10 : 0.4,
      alpha_i: slopeSum / STEPS * DEG, alpha_l0: -liftSum / STEPS * DEG,
    };
  }

  // 1차 추세 + Matern 5/2 커널의 가중합
  function predict(model, f) {
    const z = model.features.map((name, i) => (f[name] - model.mean[i]) / model.std[i]);
    const value = {};
    for (const target of ["cl", "ln_cd"]) {
      const part = model.parts[target];
      let trend = part.intercept, sum = 0;
      z.forEach((v, i) => { trend += v * part.coef[i]; });
      model.x.forEach((row, k) => {
        let d2 = 0;
        for (let i = 0; i < z.length; i++) d2 += ((z[i] - row[i]) / part.lengths[i]) ** 2;
        const d = Math.sqrt(5 * d2);
        sum += part.weights[k] * (1 + d + d * d / 3) * Math.exp(-d);
      });
      value[target] = trend + part.scale * part.amplitude * sum;
    }
    return { cl: value.cl, cd: Math.exp(value.ln_cd) };
  }

  // 화면에 적는 단위(도, 백만, %)의 100배. 소수 둘째 자리에서 자르려고 쓴다
  const hundredths = (name, v) => Math.round((name === "alpha" ? 100 * v : name === "ln_re" ? Math.exp(v) / 1e4 : 1e4 * v) * 1e6) / 1e6;

  // 학습 범위를 안쪽으로 잘라 적는다. 반올림하면 최대 캠버 6.998%가 7.00%로 보여, 7%에서 멈추는 까닭을 알 수 없다
  function rangeText(name, [low, high]) {
    return `${(Math.ceil(hundredths(name, low)) / 100).toFixed(2)}~${(Math.floor(hundredths(name, high)) / 100).toFixed(2)}`;
  }

  // 벗어난 값은 바깥쪽으로 자른다
  function describe(name, value, limit) {
    const v = ((value < limit[0] ? Math.floor : Math.ceil)(hundredths(name, value)) / 100).toFixed(2), span = rangeText(name, limit);
    if (name === "alpha") return `받음각 ${v}도가 학습 범위 ${span}도 밖이다.`;
    if (name === "ln_re") return `Re ${v}백만이 학습 범위 ${span}백만 밖이다.`;
    const word = { t: "두께", camber: "최대 캠버", camber_x: "최대 캠버 위치" }[name];
    return `${word} ${v}%가 학습 범위 ${span}% 밖이다.`;
  }

  // 공개 규칙. 범위 밖, 앞전 하중, 물리 하한 중 하나면 멈춘다
  function decide(limits, f, cd) {
    const reasons = [];
    for (const name of ["alpha", "ln_re", "t", "camber", "camber_x"]) {
      if (name === "camber_x" && f.camber === 0) continue;
      if (f[name] < limits[name][0] || f[name] > limits[name][1]) reasons.push(describe(name, f[name], limits[name]));
    }
    const j = Math.abs(f.alpha - f.alpha_i) / DEG / f.t;
    const digits = j.toFixed(2) !== limits.j.toFixed(2) ? 2 : 4; // 문턱을 살짝 넘으면 두 자리로는 같아 보인다
    if (j > limits.j) reasons.push(`앞전 하중 J(${j.toFixed(digits)})가 문턱(${limits.j.toFixed(digits)})보다 크다. 두께에 비해 받음각이 이상 받음각에서 멀다.`);
    const floor = 2 * 1.328 / Math.sqrt(Math.exp(f.ln_re));
    if (!(cd >= floor)) reasons.push(`예측 항력(${cd.toFixed(5)})이 물리 하한(${floor.toFixed(5)}) 이상이 아니다.`);
    return { j, stop: reasons.length > 0, reason: reasons.join(" ") };
  }

  // 4자리 익형 한 조건의 예측과 판정
  function judge(model, m, p, t, alpha, re) {
    const f = features(m, p, t, alpha, re);
    const value = predict(model, f);
    return { ...value, ...decide(model.limits, f, value.cd) };
  }

  return { camberLine, outline, features, predict, rangeText, decide, judge };
})();

if (typeof module !== "undefined") module.exports = AbstainModel;
