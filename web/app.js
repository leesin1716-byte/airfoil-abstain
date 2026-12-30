// 손잡이로 바꾼 익형의 예측과 신호, 1,000건 시험 결과를 그리는 화면 코드
"use strict";

const $ = (id) => document.getElementById(id);
const { model, cases, facts } = DATA;
const { limits } = model;
const { NU, DRAG_SCALE } = AbstainModel;
const signed = (v, digits) => (v > 0 ? "+" : v < 0 ? "-" : "") + Math.abs(v).toFixed(digits);
const percent = (v) => `${(100 * v).toFixed(1)}%`;
const count = (n) => n.toLocaleString("en-US");
const mark = (kind) => `<svg aria-hidden="true"><use href="#m-${kind}"/></svg>`;
const table = (head, body) => `<thead><tr>${head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>` +
  body.map(([name, ...cells]) => `<tr><th scope="row">${name}</th>${cells.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("") + "</tbody>";

/* 조건의 이름, 단위, 예측 제공 범위. 레이놀즈수는 코드 길이 1 m 의 유속으로 바꿔 적는다 */
const NAME = { t: ["두께", "%"], camber: ["캠버", "%"], camber_x: ["캠버 위치", "%"], alpha: ["받음각", "도"], ln_re: ["유속", " m/s"] };
const speed = (re) => (re * NU).toFixed(1);
const range = (name, limits) => name === "ln_re"
  ? [Math.ceil(10 * NU * Math.exp(limits[name][0])), Math.floor(10 * NU * Math.exp(limits[name][1]))].map((v) => (v / 10).toFixed(1))
  : AbstainModel.rangeText(name, limits[name]).split("~");
const J_NAME = "앞전 하중 지수<small>이상 받음각과의 차이÷두께</small>";

// 보류 사유를 이름, 값, 예측 제공 범위로 적는다. knobs 는 첫 화면에서 손잡이와 같은 자릿수로 적은 값과 범위다
function reasonTable(got, limits, re, cd, knobs) {
  const list = got.out.map(({ name, value }) => [NAME[name][0], ...(knobs ? knobs(name) : [(name === "ln_re" ? speed(re) : value) + NAME[name][1], range(name, limits).join("~") + NAME[name][1]])]);
  const digits = got.j.toFixed(2) === limits.j.toFixed(2) ? 4 : 2; // 임계값을 살짝 넘으면 두 자리로는 같아 보인다
  if (got.heavy) list.push([J_NAME, got.j.toFixed(digits), `${limits.j.toFixed(digits)} 이하`]);
  if (got.low) list.push(["예측 항력계수", cd.toFixed(5), `${got.floor.toFixed(5)} 이상`]);
  return `<table>${table(["보류 사유", "값", "예측 제공 범위"], list)}</table>`;
}

/* 첫 화면. 1,000건 전체를 학습한 모델을 쓴다 */
const INPUTS = ["t", "m", "p", "alpha", "re"]; // 두께 %, 캠버 %, 캠버 위치 10%, 받음각 도, 레이놀즈수 백만
const EXAMPLES = { plain: [12, 2, 4, 4, 4], steep: [12, 2, 4, 12, 4], thin: [6, 2, 4, 6, 4], slow: [12, 2, 4, 4, 1.5] };
// 손잡이의 자릿수로 적은 예측 제공 범위. 실제 범위보다 넓어 보이지 않게 안쪽으로 자른다
const GRAIN = { t: [100, 1, 0], camber: [100, 1, 0], camber_x: [100, 10, 0], alpha: [1, 0.1, 1], ln_re: [NU, 1, 0] }; // 배율, 눈금, 소수 자리
const ends = (name) => limits[name].map((v, i) => {
  const [scale, grain, digits] = GRAIN[name];
  return ((i ? Math.floor : Math.ceil)((name === "ln_re" ? Math.exp(v) : v) * scale / grain - (i ? -1e-9 : 1e-9)) * grain).toFixed(digits);
});
const read = () => INPUTS.map((id) => Number($(id).value));
const field = (name) => document.querySelector(`[data-name=${name}]`);

function arrow(kind, x, y, dx, dy, head) { // 머리까지 더한 길이가 (dx, dy) 다
  const length = Math.hypot(dx, dy), size = Math.min(head, length), [ux, uy] = [dx / length, dy / length];
  const [bx, by] = [x + dx - ux * size, y + dy - uy * size], half = size * 0.48;
  return `<path class="${kind}" d="M${x} ${y}L${bx} ${by}"/><path class="${kind}-head" d="M${x + dx} ${y + dy}L${bx - uy * half} ${by + ux * half}L${bx + uy * half} ${by - ux * half}Z"/>`;
}

function drawAirfoil(t, m, p, alpha, re, got) {
  const svg = $("airfoil"), w = svg.clientWidth, h = svg.clientHeight, narrow = w < 680;
  const chord = 0.6 * w, turn = alpha * Math.PI / 180, [ox, oy] = [0.33 * w, 0.63 * h]; // 코드의 앞에서 4분의 1 되는 곳. 힘이 여기서 나온다
  const at = ([x, z]) => {
    const dx = (x - 0.25) * chord, dz = z * chord;
    return [ox + dx * Math.cos(turn) + dz * Math.sin(turn), oy + dx * Math.sin(turn) - dz * Math.cos(turn)];
  };
  const points = AbstainModel.outline(m, p, t).map(at);
  const heights = (from, to) => points.filter(([x]) => x > from && x < to).map(([, y]) => y); // 글자가 익형에 걸리지 않게 그 구간의 위아래 끝을 잰다

  let out = `<text x="${narrow ? 12 : 18}" y="${narrow ? 24 : 30}" class="strong">익형 번호 NACA ${m}${m ? p : 0}${String(t).padStart(2, "0")}</text>`;
  const left = narrow ? 12 : 18, flow = re * 1e6 * NU / 125 * 0.15 * w; // 흐름 화살표의 길이는 유속에 비례한다
  for (const f of [0.27, 0.41, 0.55, 0.69, 0.83]) out += arrow("flow", left, f * h, flow, 0, 8);
  out += `<text x="${left}" y="${h - 12}">유속 ${Math.round(re * 1e6 * NU)} m/s</text>`;

  const reach = 0.75 * chord + 0.05 * w, [ex, ey] = [ox + reach * Math.cos(turn), oy + reach * Math.sin(turn)];
  out += `<path class="guide" d="M${ox} ${oy}H${ox + reach + 6}M${ox} ${oy}L${ex} ${ey}"/>`;
  out += `<path class="angle" d="M${ox + reach} ${oy}A${reach} ${reach} 0 0 ${alpha < 0 ? 0 : 1} ${ex} ${ey}"/>`;
  const [ax, ay] = [ox + reach + 10, oy + reach * Math.sin(turn / 2) + 5];
  out += narrow ? `<text x="${ax - 2}" y="${ay - 9}">받음각<tspan x="${ax - 2}" dy="19">${alpha.toFixed(1)}도</tspan></text>` : `<text x="${ax}" y="${ay}">받음각 ${alpha.toFixed(1)}도</text>`;
  out += `<path class="body${got.stop ? " hold" : ""}" d="M${points.map((q) => q.map((v) => v.toFixed(1)).join(" ")).join("L")}Z"/>`;

  if (!got.stop) {
    const { lift, drag } = AbstainModel.arrows(got.cl, got.cd, (oy - 34) / 1.85), head = narrow ? 11 : 14; // 가장 큰 양력계수 1.8 이 그림 안에 든다
    const label = Math.min(...heights(ox + 10, ox + 110)) - (narrow ? 12 : 16);
    out += `<path class="leader" d="M${ox + drag - 3} ${oy - 4}V${label + 5}"/><text x="${ox + 14}" y="${label}">항력(${DRAG_SCALE}배 확대)</text>`;
    out += arrow("force", ox, oy, drag, 0, head);
    if (Math.abs(lift) > 2) {
      const edge = heights(ox - 60, ox), y = lift > 0 ? Math.min(oy - lift + 12, Math.min(...edge) - 8) : Math.max(oy - lift, Math.max(...edge) + 20);
      out += arrow("force", ox, oy, 0, -lift, head) + `<text x="${ox - 14}" y="${y}" text-anchor="end">양력</text>`;
    }
    out += `<circle class="force-head" cx="${ox}" cy="${oy}" r="${narrow ? 3.5 : 4.5}"/>`;
  }
  svg.innerHTML = out;
  svg.setAttribute("aria-label", `NACA ${m}${m ? p : 0}${String(t).padStart(2, "0")}, 받음각 ${alpha.toFixed(1)}도, ${got.stop ? "예측 보류" : `양력계수 ${got.cl.toFixed(3)}, 항력계수 ${got.cd.toFixed(5)}`}`);
}

function update() {
  const [t, m, p, alpha, re] = read(), got = AbstainModel.judge(model, m, p, t, alpha, re * 1e6);
  const shown = { t: `${t}%`, camber: `${m}%`, camber_x: `${p * 10}%`, alpha: `${alpha.toFixed(1)}도`, ln_re: `${Math.round(re * 1e6 * NU)} m/s` };
  for (const [name, text] of Object.entries(shown)) {
    const box = field(name), out = got.out.some((o) => o.name === name);
    box.classList.toggle("out", out);
    box.querySelector("output").textContent = text;
    box.querySelector("input").setAttribute("aria-valuetext", text + (out ? ", 예측 제공 범위 밖" : ""));
  }
  field("camber_x").classList.toggle("unused", m === 0); // 캠버가 0이면 위치가 정해지지 않는다

  const state = got.stop ? "예측 보류" : "예측 제공";
  if ($("state").textContent !== state) $("state").textContent = state;
  $("signal").classList.toggle("hold", got.stop);
  $("result").innerHTML = got.stop ? reasonTable(got, limits, re * 1e6, got.cd, (name) => [shown[name], ends(name).join("~") + NAME[name][1]])
    : `<dl><div><dt>양력계수</dt><dd>${got.cl.toFixed(3)}</dd></div><div><dt>항력계수</dt><dd>${got.cd.toFixed(5)}</dd></div>` +
      `<div class="index"><dt>${J_NAME}</dt><dd>${got.j.toFixed(2)}<small>${limits.j.toFixed(2)} 이하</small></dd></div></dl>`;
  drawAirfoil(t, m, p, alpha, re, got);

  const now = [t, m, p, alpha, re].join();
  document.querySelectorAll("[data-example]").forEach((b) => b.setAttribute("aria-pressed", String(EXAMPLES[b.dataset.example].join() === now)));
}

// 손잡이 아래의 띠와 눈금
for (const [name, id, unit] of [["t", "t", 1], ["camber", "m", 1], ["camber_x", "p", 10], ["alpha", "alpha", 1], ["ln_re", "re", 1e6 * NU]]) {
  const { min, max } = $(id), at = ends(name).map((v) => (v / unit - min) / (max - min));
  field(name).style.cssText = `--from:${at[0]};--to:${at[1]}`;
  field(name).insertAdjacentHTML("beforeend", `<small>${ends(name).map((v) => `<span>${v}${NAME[name][1]}</span>`).join("")}</small>`);
}

let moving = 0;
function moveTo(goal) { // 예시를 누르면 손잡이와 익형이 바뀌는 과정을 잠깐 보여 준다
  const from = read(), start = performance.now(), time = matchMedia("(prefers-reduced-motion: reduce)").matches ? 1 : 500;
  const frame = (now) => {
    const s = Math.min(1, Math.max(0, (now - start) / time)), k = s * s * (3 - 2 * s);
    INPUTS.forEach((id, i) => { $(id).value = from[i] + k * (goal[i] - from[i]); });
    update();
    if (s < 1) moving = requestAnimationFrame(frame);
  };
  cancelAnimationFrame(moving);
  moving = requestAnimationFrame(frame);
}
INPUTS.forEach((id) => $(id).addEventListener("input", () => { cancelAnimationFrame(moving); update(); }));
$("controls").addEventListener("submit", (e) => e.preventDefault());
document.querySelectorAll("[data-example]").forEach((b) => b.addEventListener("click", () => moveTo(EXAMPLES[b.dataset.example])));

/* 1,000건 시험 결과. 저장된 교차검증 예측을 쓴다 */
const LABEL = { ok: "정상 제공", missed: "미검출 오류", saved: "사전 차단", wasted: "불필요한 보류" };
const VERDICT = { 지킴: "충족", 깨짐: "초과", 보류: "판단 보류", "자료 부족": "자료 부족" };
const rows = cases.rows.map((r) => {
  const c = Object.fromEntries(cases.columns.map((name, i) => [name, r[i]]));
  c.kind = c.stop ? (c.fail ? "saved" : "wasted") : c.fail ? "missed" : "ok";
  c.error = 100 * (c.cd_pred / c.cd - 1);
  return c;
}).sort((a, b) => a.cd - b.cd);
const missed = rows.filter((c) => c.kind === "missed").sort((a, b) => Math.abs(b.error) - Math.abs(a.error));

const book = facts.ledger, cell = (key, kind) => `<b>${count(book[key])}</b><small>${mark(kind)}${LABEL[kind]}</small>`, sum = (...keys) => `<b>${count(keys.reduce((s, k) => s + book[k], 0))}</b>`;
$("ledger").innerHTML = "<caption>예측 제공과 보류에 따른 조건 수</caption>" + table(["구분", "허용 오차 이내", "허용 오차 초과", "합계"], [
  ["예측 제공", cell("answered_ok", "ok"), cell("missed", "missed"), sum("answered_ok", "missed")],
  ["예측 보류", cell("wasted", "wasted"), cell("saved", "saved"), sum("wasted", "saved")],
  ["합계", sum("answered_ok", "wasted"), sum("missed", "saved"), sum("answered_ok", "wasted", "missed", "saved")],
]);
$("tested").innerHTML = `<div><dt>1,000건 시험의 허용 오차 초과</dt><dd>${sum("missed", "saved")}건</dd></div><div><dt>그중 사전 차단(예측 보류)</dt><dd>${count(book.saved)}건</dd></div><div><dt>그중 미검출(예측 제공)</dt><dd>${count(book.missed)}건</dd></div>`;
$("rates").innerHTML = "<caption>실패율과 판정(신뢰 상한 5% 이하이면 충족)</caption>" + table(["구분", "오류/전체", "실패율", "95% 신뢰 상한", "판정"],
  [["전체 조건", facts.answer_all], ["예측 제공 조건", facts.answered], ["모델 선택에 쓰지 않은 조건", facts.fresh]]
    .map(([name, r]) => [name, `${r.failures}/${count(r.n)}`, percent(r.rate), percent(r.high), VERDICT[r.verdict]])) +
  "<tfoot><tr><td colspan=\"5\">실패율은 허용 오차(항력계수 5%, 양력계수 0.03)를 벗어난 비율<br>판단 보류는 신뢰 하한 5% 이하, 상한 5% 초과</td></tr></tfoot>";
$("rerun").textContent = `재실험 결과이며, 1차 실험에서는 항력 모델의 학습이 실패하여 예측을 제공한 ${facts.first.n}건 가운데 ${facts.first.failures}건이 허용 오차를 벗어났다.`;
$("filter").insertAdjacentHTML("beforeend", [["all", "전체"], ...Object.entries(LABEL)].map(([kind, name]) =>
  `<label><input type="radio" name="show" value="${kind}"><span>${kind === "all" ? "" : mark(kind)}${name} ${count(kind === "all" ? rows.length : rows.filter((c) => c.kind === kind).length)}</span></label>`).join(""));

let shown = rows, picked = missed[0], spot = () => [0, 0];
const DIAMOND = (x, y, r) => `M${x} ${y - r}L${x + r} ${y}L${x} ${y + r}L${x - r} ${y}Z`;

function drawPlot() {
  const svg = $("scatter"), w = svg.clientWidth, h = svg.clientHeight;
  const [left, right, top, bottom] = [44, 12, 10, 28];
  const [low, high] = [Math.log(0.0065), Math.log(0.05)], edge = Math.asinh(100 / 2);
  const px = (cd) => left + (w - left - right) * (Math.log(cd) - low) / (high - low);
  const py = (e) => top + (h - top - bottom) * (1 - Math.asinh(e / 2) / edge) / 2; // 작은 오차가 보이도록 가운데를 넓힌 눈금
  spot = (c) => [px(c.cd), py(c.error)];
  let out = `<rect class="band" x="${left}" width="${w - left - right}" y="${py(5)}" height="${py(-5) - py(5)}"/>`;
  for (const e of [-50, -20, -5, 0, 5, 20, 50])
    out += `<line class="${e ? "grid" : "zero"}" x1="${left}" x2="${w - right}" y1="${py(e)}" y2="${py(e)}"/><text class="tick" x="${left - 7}" y="${py(e) + 5}" text-anchor="end">${e > 0 ? "+" : ""}${e}</text>`;
  for (const cd of [0.007, 0.01, 0.015, 0.02, 0.03, 0.045])
    out += `<text class="tick" x="${px(cd)}" y="${h - 7}" text-anchor="middle">${cd}</text>`;
  for (const kind of ["ok", "wasted", "saved", "missed"]) // 허용 오차를 벗어난 조건을 맨 위에 그린다
    for (const c of shown) {
      if (c.kind !== kind) continue;
      const [x, y] = spot(c).map((v) => Number(v.toFixed(1)));
      out += c.fail ? `<path class="dot-${kind}" d="${DIAMOND(x, y, 6.5)}"/>` : `<circle class="dot-${kind}" cx="${x}" cy="${y}" r="3.4"/>`;
    }
  svg.innerHTML = out + `<g id="near"></g><circle class="picked" id="picked" r="11"/>`;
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
  $("position").textContent = `${count(shown.indexOf(c) + 1)} / ${count(shown.length)}`;
  $("prev").setAttribute("aria-disabled", String(c === shown[0])); // disabled 로 막으면 키보드 초점이 사라진다
  $("next").setAttribute("aria-disabled", String(c === shown[shown.length - 1]));
  const line = (name, cl, cd) => [name, cl.toFixed(4), cd.toFixed(5), `${signed(100 * (cd / c.cd - 1), 1)}%`];
  const own = { ...cases.limits[c.fold], j: c.j_limit }, got = AbstainModel.decide(own, { ...c, ln_re: Math.log(c.re) }, c.cd_pred, c.j);
  const about = [["두께", percent(c.t)], ...(c.camber ? [["캠버", percent(c.camber)], ["캠버 위치", `${(100 * c.camber_x).toFixed(0)}%`]] : []),
    ["받음각", `${c.alpha.toFixed(1)}도`], ["유속", `${speed(c.re)} m/s`], ...(c.stop ? [] : [["앞전 하중 지수", `${c.j.toFixed(2)}(임계값 ${c.j_limit.toFixed(2)})`]])];
  $("detail").innerHTML = `<h3>${mark(c.kind)}${LABEL[c.kind]}</h3>` +
    `<table>${table(["구분", "양력계수", "항력계수", "항력 오차"], [["정답<small>RANS 유동 해석</small>", c.cl.toFixed(4), c.cd.toFixed(5), "기준"], line("AI 예측", c.cl_pred, c.cd_pred), line("비교 모델<small>NeuralFoil</small>", c.nf_cl, c.nf_cd)])}</table>` +
    `<dl>${about.map(([name, value]) => `<div><dt>${name}</dt><dd>${value}</dd></div>`).join("")}</dl>` + (c.stop ? reasonTable(got, own, c.re, c.cd_pred) : "");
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
    const [a, b] = spot(c), d = Math.hypot(a - x, b - y) - (c.fail ? 3 : 0); // 마름모는 표시가 더 크다
    if (d < gap) [best, gap] = [c, d];
  }
  return best;
}

$("scatter").addEventListener("click", (e) => { const c = nearest(e); if (c) pick(c); });
$("scatter").addEventListener("pointermove", (e) => {
  const c = e.pointerType === "mouse" && nearest(e);
  if (!c) { $("near").innerHTML = ""; return; }
  const [x, y] = spot(c), flip = x > $("scatter").clientWidth - 150;
  $("near").innerHTML = `<circle class="near" cx="${x}" cy="${y}" r="8"/><text class="tip" x="${x + (flip ? -14 : 14)}" y="${Math.max(16, y - 10)}" text-anchor="${flip ? "end" : "start"}">항력 오차 ${signed(c.error, 1)}%</text>`;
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

$("missed-table").innerHTML = table(["항력 오차(%)", "두께(%)", "받음각(도)", "유속(m/s)", "앞전 하중 지수", "정답 항력계수", "예측 항력계수", "양력계수 오차"],
  missed.map((c) => [signed(c.error, 1), (100 * c.t).toFixed(1), c.alpha.toFixed(1), speed(c.re), c.j.toFixed(2), c.cd.toFixed(5), c.cd_pred.toFixed(5), signed(c.cl_pred - c.cl, 4)]));

update();
show("all");
let width = innerWidth;
addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; update(); drawPlot(); } });
