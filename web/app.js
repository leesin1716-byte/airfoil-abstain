// 슬라이더 판정과 1000건 산점도를 그리고 누름, 키보드 조작을 잇는 화면 코드
"use strict";

const $ = (id) => document.getElementById(id);
const { model, cases, facts } = DATA;
const { limits } = model;
const signed = (v, digits) => (v > 0 ? "+" : v < 0 ? "-" : "") + Math.abs(v).toFixed(digits);
const use = (kind) => `<svg aria-hidden="true"><use href="#m-${kind}"/></svg>`;

/* 위쪽 글의 숫자 */
const text = {
  ...facts,
  answered: facts.answered_ok + facts.missed,
  stopped: facts.saved + facts.wasted,
  failure_high: (100 * facts.failure_high).toFixed(1) + "%",
  fresh_high: (100 * facts.fresh_high).toFixed(1) + "%",
  cd_median_first: (100 * facts.cd_median_first).toFixed(1) + "%",
  cd_median_post: (100 * facts.cd_median_post).toFixed(2) + "%",
};
document.querySelectorAll("[data-fact]").forEach((el) => { el.textContent = text[el.dataset.fact]; });

/* 조건 바꾸기. 여기서는 1000건으로 맞춘 모델만 쓴다 */
const INPUTS = ["t", "m", "p", "alpha", "re"];
const EXAMPLES = { // 두께 %, 캠버 %, 캠버 위치 10%, 받음각, Re 백만
  plain: [12, 2, 4, 4, 4],
  thin: [6, 2, 4, -4.8, 4],
  outside: [12, 2, 4, 4, 7.5],
};
const GAUGE = 4; // J 막대의 끝 값
let peeking = false;

function drawAirfoil(m, p, t, alpha, stop) {
  const svg = $("airfoil"), w = svg.clientWidth, h = svg.clientHeight;
  const chord = Math.min(w * 0.66, 520), turn = alpha * Math.PI / 180;
  const at = ([x, z]) => { // 코드의 가운데를 두고 받음각만큼 앞전을 든다
    const dx = (x - 0.5) * chord, dz = z * chord;
    return [w / 2 + dx * Math.cos(turn) + dz * Math.sin(turn), h / 2 + dx * Math.sin(turn) - dz * Math.cos(turn)];
  };
  const shape = AbstainModel.outline(m, p, t).map((q) => at(q).map((v) => v.toFixed(1)).join(" ")).join("L");
  const left = w / 2 - chord / 2 - 14;
  const arrows = [0.2, 0.35, 0.5, 0.65, 0.8].map((f) => {
    const y = (f * h).toFixed(1);
    return `<path class="flow" d="M${(left * 0.18).toFixed(1)} ${y}H${left.toFixed(1)}m-7 -4l7 4l-7 4"/>`;
  }).join("");
  svg.innerHTML = '<defs><pattern id="hatch" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">' +
    `<path d="M0 0V9" stroke="#20301f" stroke-width="2"/></pattern></defs>${arrows}<path class="body-${stop ? "stop" : "answer"}" d="M${shape}Z"/>`;
}

function update() {
  const [t, m, p, alpha, re] = INPUTS.map((id) => Number($(id).value));
  const got = AbstainModel.judge(model, m, p, t, alpha, re * 1e6);
  const naca = `${m}${m ? p : 0}${String(t).padStart(2, "0")}`;

  $("t-out").textContent = `${t}%`;
  $("m-out").textContent = `${m}%`;
  $("p-out").textContent = m ? `앞에서 ${p * 10}%` : "캠버 없음";
  $("alpha-out").textContent = `${alpha.toFixed(1)}도`;
  $("re-out").textContent = `${re.toFixed(1)}백만`;
  $("p").disabled = m === 0;
  const value = { t: t / 100, m: m / 100, p: p / 10, alpha, re: Math.log(re * 1e6) };
  for (const [id, name] of Object.entries({ t: "t", m: "camber", p: "camber_x", alpha: "alpha", re: "ln_re" })) {
    const out = !(id === "p" && m === 0) && (value[id] < limits[name][0] || value[id] > limits[name][1]);
    $(id).closest(".field").classList.toggle("out", out);
    $(id).setAttribute("aria-valuetext", $(`${id}-out`).textContent + (out ? ", 학습 범위 밖" : ""));
  }

  const hidden = got.stop && !peeking;
  $("verdict").classList.toggle("is-stop", got.stop);
  $("state").textContent = got.stop ? "멈춤" : "답함";
  $("reason").textContent = got.stop ? `${got.reason} 같은 조건의 RANS 해석이 필요하다.` : "학습 범위 안이고 앞전 하중도 문턱 아래라 예측값을 낸다.";
  $("peek").hidden = !got.stop;
  $("peek").textContent = peeking ? "참고값 숨기기" : "참고값 보기";
  $("peek").setAttribute("aria-expanded", String(peeking));
  $("values").hidden = hidden;
  $("cl").textContent = hidden ? "" : got.cl.toFixed(4);
  $("cd").textContent = hidden ? "" : got.cd.toFixed(5);

  $("j").textContent = got.j.toFixed(2) + (got.j > limits.j ? ", 문턱을 넘음" : "");
  $("j-bar").style.width = `${Math.min(100, 100 * got.j / GAUGE)}%`;
  $("j-bar").parentElement.classList.toggle("over", got.j > limits.j);
  $("command").innerHTML = ["python -m abstain predict", `--naca ${naca}`, `--alpha ${alpha}`, `--re ${re}e6`].map((s) => `<span>${s}</span>`).join(" ");
  $("mini-state").parentElement.classList.toggle("is-stop", got.stop);
  $("mini-state").textContent = got.stop ? "멈춤" : "답함";
  $("mini-value").textContent = hidden ? `J ${got.j.toFixed(2)}, CD 숨김` : `J ${got.j.toFixed(2)}, CD ${got.cd.toFixed(5)}`;
  $("airfoil-text").textContent = `NACA ${naca}, 받음각 ${alpha.toFixed(1)}도, Re ${re.toFixed(1)}백만`;
  drawAirfoil(m, p, t, alpha, got.stop);

  const now = [t, m, p, alpha, re].join();
  document.querySelectorAll("[data-example]").forEach((b) => {
    if (b.dataset.example !== "missed") b.setAttribute("aria-pressed", String(EXAMPLES[b.dataset.example].join() === now));
  });
}

for (const [id, name, unit] of [["t", "t", "%"], ["m", "camber", "%"], ["p", "camber_x", "%"], ["alpha", "alpha", "도"], ["re", "ln_re", "백만"]])
  $(`${id}-range`).textContent = `학습 범위 ${AbstainModel.rangeText(name, limits[name])}${unit}`;
$("j-limit").style.left = `${100 * limits.j / GAUGE}%`;
$("j-limit-text").textContent = `세로선이 문턱 ${limits.j.toFixed(2)}이다. 학습 자료의 80% 지점이다.`;

INPUTS.forEach((id) => $(id).addEventListener("input", () => { peeking = false; update(); }));
$("controls").addEventListener("submit", (e) => e.preventDefault());
$("peek").addEventListener("click", () => { peeking = !peeking; update(); });

/* 1000건. 여기서는 저장된 교차검증 예측만 쓴다 */
const LABEL = { ok: "답했고 맞음", missed: "답했는데 틀림(놓침)", saved: "멈췄고 틀렸을 것(막음)", wasted: "멈췄지만 맞았을 것(헛걸음)" };
const rows = cases.rows.map((r) => {
  const c = Object.fromEntries(cases.columns.map((name, i) => [name, r[i]]));
  c.kind = c.stop ? (c.fail ? "saved" : "wasted") : c.fail ? "missed" : "ok";
  c.error = 100 * (c.cd_pred / c.cd - 1);
  return c;
}).sort((a, b) => a.cd - b.cd);
const missed = rows.filter((c) => c.kind === "missed").sort((a, b) => Math.abs(b.error) - Math.abs(a.error));
let shown = rows, picked = missed[0] || rows[0], spot = () => [0, 0];

const DIAMOND = (x, y, r) => `M${x} ${y - r}L${x + r} ${y}L${x} ${y + r}L${x - r} ${y}Z`;

function drawPlot() {
  const svg = $("scatter"), w = svg.clientWidth, h = svg.clientHeight;
  const [left, right, top, bottom] = [44, 12, 10, 26];
  const [low, high] = [Math.log(0.0065), Math.log(0.05)], edge = Math.asinh(100 / 2);
  const px = (cd) => left + (w - left - right) * (Math.log(cd) - low) / (high - low);
  const py = (e) => top + (h - top - bottom) * (1 - Math.asinh(e / 2) / edge) / 2; // 가운데를 넓힌 눈금
  spot = (c) => [px(c.cd), py(c.error)];
  let out = `<rect class="band" x="${left}" width="${w - left - right}" y="${py(5)}" height="${py(-5) - py(5)}"/>`;
  for (const e of [-50, -20, -5, 0, 5, 20, 50])
    out += `<line class="${e ? "grid" : "zero"}" x1="${left}" x2="${w - right}" y1="${py(e)}" y2="${py(e)}"/><text class="tick" x="${left - 7}" y="${py(e) + 4}" text-anchor="end">${e > 0 ? "+" : ""}${e}</text>`;
  for (const cd of [0.007, 0.01, 0.015, 0.02, 0.03, 0.045])
    out += `<line class="grid" x1="${px(cd)}" x2="${px(cd)}" y1="${top}" y2="${h - bottom}"/><text class="tick" x="${px(cd)}" y="${h - 7}" text-anchor="middle">${cd}</text>`;
  for (const kind of ["ok", "wasted", "saved", "missed"]) // 틀린 건을 맨 위에 그린다
    for (const c of shown) {
      if (c.kind !== kind) continue;
      const [x, y] = spot(c).map((v) => Number(v.toFixed(1)));
      out += c.fail ? `<path class="dot-${kind}" d="${DIAMOND(x, y, 6.5)}"/>` : `<circle class="dot-${kind}" cx="${x}" cy="${y}" r="3.4"/>`;
    }
  svg.innerHTML = out + '<g id="near"></g><circle class="picked" id="picked" r="11"/>';
  movePick();
}

function movePick() {
  const [x, y] = spot(picked);
  $("picked").setAttribute("cx", x);
  $("picked").setAttribute("cy", y);
}

function pick(c) {
  picked = c;
  movePick();
  $("position").textContent = `${shown.indexOf(c) + 1} / ${shown.length}`;
  $("prev").setAttribute("aria-disabled", String(c === shown[0])); // disabled 로 막으면 키보드 초점이 사라진다
  $("next").setAttribute("aria-disabled", String(c === shown[shown.length - 1]));
  const line = (name, cl, cd, base) => `<tr><th scope="row">${name}</th><td>${cl.toFixed(4)}</td><td>${cd.toFixed(5)}</td>` +
    `<td>${base ? `${signed(100 * (cd / c.cd - 1), 1)}%` : ""}</td></tr>`;
  const why = c.stop ? c.reason : `앞전 하중 J(${c.j.toFixed(2)})가 문턱(${c.j_limit.toFixed(2)})을 넘지 않고 학습 범위 안이라 답했다.`;
  $("detail").innerHTML = `<h3>${use(c.kind)}${LABEL[c.kind]}</h3>` +
    `<p>두께 ${(100 * c.t).toFixed(1)}%, ${c.camber ? `최대 캠버 ${(100 * c.camber).toFixed(1)}%(앞에서 ${(100 * c.camber_x).toFixed(0)}%)` : "캠버 없음"}, 받음각 ${c.alpha.toFixed(1)}도, Re ${(c.re / 1e6).toFixed(2)}백만</p>` +
    '<table><thead><tr><th scope="col">값</th><th scope="col">CL</th><th scope="col">CD</th><th scope="col">CD 차이</th></tr></thead><tbody>' +
    line("RANS 정답", c.cl, c.cd, false) + line("모델 예측", c.cl_pred, c.cd_pred, true) + line("NeuralFoil", c.nf_cl, c.nf_cd, true) +
    `</tbody></table><p>${why}</p><p class="source">NeuralFoil은 보정하지 않은 값이다. 자료 이름 ${c.name}</p>`;
}

function step(by) {
  const i = Math.max(0, Math.min(shown.length - 1, shown.indexOf(picked) + by));
  pick(shown[i]);
}

function show(kind) {
  shown = kind === "all" ? rows : rows.filter((c) => c.kind === kind);
  document.querySelector(`[name=show][value=${kind}]`).checked = true;
  drawPlot();
  pick(shown.includes(picked) ? picked : shown[0]);
}

function nearest(event) {
  const box = $("scatter").getBoundingClientRect(), x = event.clientX - box.left, y = event.clientY - box.top;
  let best = null, gap = 26;
  for (const c of shown) {
    const [a, b] = spot(c), d = Math.hypot(a - x, b - y) - (c.fail ? 3 : 0); // 틀린 건은 표시가 더 크다
    if (d < gap) [best, gap] = [c, d];
  }
  return best;
}

$("scatter").addEventListener("click", (e) => { const c = nearest(e); if (c) pick(c); });
$("scatter").addEventListener("pointermove", (e) => {
  const c = e.pointerType === "mouse" && nearest(e);
  if (!c) { $("near").innerHTML = ""; return; }
  const [x, y] = spot(c), flip = x > $("scatter").clientWidth - 150;
  $("near").innerHTML = `<circle class="near" cx="${x}" cy="${y}" r="8"/><text class="tip" x="${x + (flip ? -14 : 14)}" y="${Math.max(16, y - 10)}" text-anchor="${flip ? "end" : "start"}">CD 오차 ${signed(c.error, 1)}%</text>`;
});
$("scatter").addEventListener("pointerleave", () => { $("near").innerHTML = ""; });
$("scatter").addEventListener("keydown", (e) => {
  const by = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageDown: 20, PageUp: -20, Home: -Infinity, End: Infinity }[e.key];
  if (by === undefined) return;
  e.preventDefault();
  step(by);
});
$("prev").addEventListener("click", () => step(-1));
$("next").addEventListener("click", () => step(1));
$("filter").addEventListener("change", (e) => show(e.target.value));

$("missed-table").innerHTML = "<thead><tr>" + ["CD 오차 %", "두께 %", "받음각", "Re 백만", "J", "정답 CD", "예측 CD", "CL 오차"].map((h) => `<th scope="col">${h}</th>`).join("") + "</tr></thead><tbody>" +
  missed.map((c) => "<tr>" + [signed(c.error, 1), (100 * c.t).toFixed(1), c.alpha.toFixed(1), (c.re / 1e6).toFixed(2), c.j.toFixed(2), c.cd.toFixed(5), c.cd_pred.toFixed(5), signed(c.cl_pred - c.cl, 4)]
    .map((v) => `<td>${v}</td>`).join("") + "</tr>").join("") + "</tbody>";

/* 예시 버튼 */
document.querySelectorAll("[data-example]").forEach((button) => button.addEventListener("click", () => {
  if (button.dataset.example === "missed") { // 놓친 건은 슬라이더 모델이 이미 배웠으므로 아래 저장된 결과로 보낸다
    picked = missed[0];
    show("missed");
    $("cases-title").scrollIntoView();
    $("scatter").focus({ preventScroll: true });
    return;
  }
  EXAMPLES[button.dataset.example].forEach((v, i) => { $(INPUTS[i]).value = v; });
  peeking = false;
  update();
}));
if (!missed.length) document.querySelector("[data-example=missed]").replaceWith("규칙이 놓친 건은 없다.");

update();
show("all");
let width = innerWidth;
addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; update(); drawPlot(); } });
