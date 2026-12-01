import * as uz from "./uz.js";

const $ = (s) => document.querySelector(s);
const esc = (v) => String(v).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const num = (v, d = 1) => v.toLocaleString("en", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (v, d = 0) => `${(v * 100).toFixed(d)}%`;
const dayName = (iso) =>
  new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", timeZone: "UTC" });
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

const state = { sheet: null, costs: null, model: null, demo: null, results: null, upload: null, store: null, level: 3, t: 0, span: 7, all: false, shown: 24, timer: null, bt: null };

const isUpload = () => state.store === state.upload;
const count = () => state.store.dates.length;
const label = (s) => (isUpload() ? s.product : `Product ${s.product}`);

function sticker(reduction) {
  const worse = reduction < 0;
  return `<span class="sticker${worse ? " worse" : ""}">${pct(Math.abs(reduction))} ${worse ? "more" : "less"}</span>`;
}

/* ---------- store, day and level controls ---------- */

function fillStores() {
  const all = [...state.demo.stores, ...(state.upload ? [state.upload] : [])];
  $("#store").innerHTML = all
    .map((s, i) => `<option value="${i}">${s === state.upload ? "Your upload" : `Store ${s.store}, never seen by the model`} (${s.series.length} products)</option>`)
    .join("");
  $("#store").value = String(all.indexOf(state.store));
}

function selectStore(store) {
  state.store = store;
  const n = count();
  const firstNew = isUpload() ? n : store.dates.findIndex((d) => d > state.demo.fit_last_day);
  const days = [];
  for (let t = Math.max(firstNew, uz.HISTORY); t < n; t++) days.push([t, `${dayName(store.dates[t])}, outcome known`]);
  days.push([n, `${dayName(uz.addDays(store.dates[n - 1], 1))}, the next day`]);
  $("#day").innerHTML = days.map(([t, text]) => `<option value="${t}">${text}</option>`).join("");
  state.t = isUpload() ? n : n - 1;
  $("#day").value = String(state.t);
  const spans = isUpload() ? [Math.min(28, n - uz.HISTORY)] : [n - firstNew, 28];
  state.span = spans[0];
  $("#windows").innerHTML = spans
    .map((d) => `<button type="button" data-span="${d}" aria-pressed="${d === state.span}">${d === n - firstNew && !isUpload() ? `The ${d} evaluation days` : `Last ${d} days`}</button>`)
    .join("");
  $("#replay-pick").innerHTML = store.replay.map((r, i) => `<option value="${i}">Product ${r.product}, ${dayName(r.date)}</option>`).join("");
  $("#hidden").hidden = store.replay.length === 0;
  state.all = false;
  fillStores();
  update();
}

function fillLevels() {
  $("#levels").insertAdjacentHTML(
    "beforeend",
    state.model.levels
      .map((lv, i) => `<label><input type="radio" name="level" value="${i}"${i === state.level ? " checked" : ""}><span>${pct(lv.fill)}</span></label>`)
      .join(""),
  );
}

function applyCosts(event) {
  event.preventDefault();
  const [price, cost, salvage] = ["#c-price", "#c-cost", "#c-salvage"].map((id) => Number($(id).value));
  const say = $("#cost-say");
  const pick = uz.levelForCosts(state.model.levels, price, cost, salvage);
  say.className = pick ? "" : "bad";
  if (!pick) {
    say.textContent = "These costs do not work: the price must be above the cost, and the cost above the value if unsold.";
    return;
  }
  const lv = state.model.levels[pick.index];
  state.level = pick.index;
  state.costs = { cost, salvage };
  document.querySelector(`#levels input[value="${pick.index}"]`).checked = true;
  say.textContent = `With these costs an extra unit pays off while its chance of selling is above ${pct(1 - pick.ratio)}. That is the ${pct(pick.ratio)} point of tomorrow's demand; the closest level here serves about ${pct(lv.fill)} of demand.${
    pick.clamped ? " Your costs point outside the levels this model was fitted for, so the nearest one is used." : ""
  }`;
  update();
}

/* ---------- order sheet ---------- */

function renderSheet() {
  const { model, store, bt } = state;
  const n = count();
  const t = state.t;
  const known = t < n;
  const date = known ? store.dates[t] : uz.addDays(store.dates[n - 1], 1);
  const trees = model.models[state.level].trees;
  const rows = store.series
    .map((s) => {
      const plan = known ? uz.planOf(s, t, date) : { date, discount: 1, holiday: 0, activity: 0 };
      const avg = uz.sevenDayAverage(s, t);
      return { name: label(s), avg, rule: bt.k * avg, q: uz.order(trees, s, t, model.eps, plan), d: known ? s.demand[t] : null };
    })
    .sort((a, b) => b.q - a.q);
  state.sheet = { date, rows };
  const left = (q, d) => (d == null ? "" : `<span class="left${q - d > 0.05 ? " some" : ""}">${num(Math.max(q - d, 0))}</span>`);
  $("#sheet thead").innerHTML = `<tr><th>Product</th><th>Sold per day, last 7 days</th><th>7-day rule ×${num(bt.k, 2)}</th><th class="uz">UnsoldZero order</th>${
    known ? "<th>Demand that day</th><th>Left unsold, rule</th><th>Left unsold, UnsoldZero</th>" : ""
  }</tr>`;
  const shown = state.all ? rows : rows.slice(0, 12);
  $("#sheet tbody").innerHTML = shown
    .map((r) => `<tr><td>${esc(r.name)}</td><td>${num(r.avg)}</td><td>${num(r.rule)}</td><td class="uz">${num(r.q)}</td>${
      known ? `<td>${r.d == null ? "<small>not recoverable</small>" : num(r.d)}</td><td>${left(r.rule, r.d)}</td><td>${left(r.q, r.d)}</td>` : ""
    }</tr>`)
    .join("");
  const sum = (f) => rows.reduce((a, r) => a + f(r), 0);
  const seen = rows.filter((r) => r.d != null);
  const tot = (f) => seen.reduce((a, r) => a + f(r), 0);
  $("#sheet tfoot").innerHTML = `<tr><td>All ${rows.length} products</td><td>${num(sum((r) => r.avg))}</td><td>${num(sum((r) => r.rule))}</td><td class="uz">${num(sum((r) => r.q))}</td>${
    known ? `<td>${num(tot((r) => r.d))}</td><td>${num(tot((r) => Math.max(r.rule - r.d, 0)))}</td><td>${num(tot((r) => Math.max(r.q - r.d, 0)))}</td>` : ""
  }</tr>`;
  $("#more").textContent = state.all ? "Show the 12 largest orders" : `Show all ${rows.length} products`;
  $("#more").hidden = rows.length <= 12;
  $("#sheet-note").innerHTML = `Over ${bt.dates.length} days in this store, at ${pct(bt.totals.fill, 1)} of demand served, UnsoldZero left ${sticker(versusBetter(bt))} unsold than the better of two store rules, the ${RULES[bt.better]}.${
    known ? "" : " No promotion is assumed for the next day."
  }`;
}

function saveSheet() {
  const cell = (v) => (/[",\n]/.test(v) ? `"${String(v).replace(/"/g, '""')}"` : v);
  const lines = ["product,order", ...state.sheet.rows.map((r) => `${cell(r.name)},${r.q.toFixed(1)}`)];
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([`${lines.join("\n")}\n`], { type: "text/csv" }));
  a.download = `unsoldzero-order-${state.sheet.date}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

/* ---------- backtest chart ---------- */

function bars(series, labels, colors, height = 250) {
  const w = 720;
  const m = { l: 44, r: 8, t: 10, b: 28 };
  const max = Math.max(...series.flatMap((a) => [...a]), 1e-9);
  const step = (w - m.l - m.r) / labels.length;
  const bw = Math.min((step * 0.8) / series.length, 26);
  const y = (v) => m.t + (height - m.t - m.b) * (1 - v / max);
  let out = `<svg viewBox="0 0 ${w} ${height}" role="img" aria-label="Unsold units per day for each way of ordering">`;
  for (const f of [0, 0.5, 1]) {
    out += `<line class="axis" x1="${m.l}" x2="${w - m.r}" y1="${y(max * f)}" y2="${y(max * f)}"/><text x="${m.l - 6}" y="${y(max * f) + 4}" text-anchor="end">${num(max * f, max < 10 ? 1 : 0)}</text>`;
  }
  const every = Math.ceil(labels.length / 8);
  labels.forEach((text, i) => {
    const x0 = m.l + step * i + (step - bw * series.length) / 2;
    series.forEach((a, j) => {
      out += `<rect x="${x0 + bw * j}" y="${y(a[i])}" width="${bw - 1}" height="${Math.max(height - m.b - y(a[i]), 0)}" fill="${colors[j]}"/>`;
    });
    if (i % every === 0) out += `<text x="${m.l + step * (i + 0.5)}" y="${height - 8}" text-anchor="middle">${text}</text>`;
  });
  return `${out}</svg>`;
}

const RULES = { rule: "7-day average rule", promo: "promotion-aware rule" };

function versusBetter(bt) {
  return 1 - bt.totals.uz.unsold / bt.totals[bt.better].unsold;
}

function renderProof() {
  const { bt } = state;
  const where = isUpload() ? "In your upload" : `In store ${state.store.store}`;
  $("#proof-say").innerHTML = `${where}, across ${bt.dates.length} days and ${num(bt.days, 0)} product-days, all three ways of ordering served <strong>${pct(bt.totals.fill, 1)}</strong> of demand. The 7-day average rule left <strong>${num(bt.totals.rule.unsold)}</strong> units unsold and the promotion-aware rule <strong>${num(bt.totals.promo.unsold)}</strong>. UnsoldZero left <strong>${num(bt.totals.uz.unsold)}</strong>, ${sticker(versusBetter(bt))} than the ${RULES[bt.better]}.`;
  if (isUpload() && !state.store.sample && state.costs) {
    const saved = (bt.totals[bt.better].unsold - bt.totals.uz.unsold) * (state.costs.cost - state.costs.salvage);
    $("#proof-say").insertAdjacentHTML(
      "beforeend",
      ` At your cost of ${num(state.costs.cost, 2)} per unit, less ${num(state.costs.salvage, 2)} recovered, that difference is worth <strong>${num(saved, 2)}</strong> over these days.`,
    );
  }
  $("#proof-chart").innerHTML = bars(
    [bt.rule.unsold, bt.promo.unsold, bt.uz.unsold],
    bt.dates.map((d) => dayName(d).slice(4)),
    ["var(--rule)", "var(--beet)", "var(--green)"],
  );
}

/* ---------- sold-out day replay ---------- */

function renderReplay() {
  const r = state.store.replay[Number($("#replay-pick").value) || 0];
  if (!r) return;
  const [a, b] = state.model.window;
  const sold = r.sales.reduce((x, y) => x + y, 0);
  const gone = r.out.map((o, h) => o === 1 && h >= a && h < b);
  const weight = gone.reduce((x, g, h) => x + (g ? state.model.profile[h - a] : 0), 0);
  const hidden = r.sales.map((_, h) => (gone[h] && weight > 0 ? (Math.max(r.demand - sold, 0) * state.model.profile[h - a]) / weight : 0));
  const w = 720;
  const height = 240;
  const m = { l: 8, r: 8, t: 22, b: 26 };
  const max = Math.max(...r.sales.map((v, h) => v + hidden[h]), 1e-9);
  const step = (w - m.l - m.r) / 24;
  const y = (v) => m.t + (height - m.t - m.b) * (1 - v / max);
  const first = gone.indexOf(true);
  let out = `<svg viewBox="0 0 ${w} ${height}" role="img" aria-label="Hourly sales and estimated hidden demand">`;
  gone.forEach((g, h) => {
    if (g) out += `<rect x="${m.l + step * h}" y="${m.t}" width="${step}" height="${height - m.t - m.b}" fill="var(--beet)" opacity=".07"/>`;
  });
  if (first >= 0) out += `<text x="${m.l + step * first + 4}" y="${m.t - 7}" style="fill:var(--beet);font-weight:600">shelf empty from ${first}:00</text>`;
  for (let h = 0; h < 24; h++) {
    const x = m.l + step * h + 3;
    const bw = step - 6;
    if (h < state.shown) {
      out += `<rect x="${x}" y="${y(r.sales[h])}" width="${bw}" height="${height - m.b - y(r.sales[h])}" fill="var(--green)"/>`;
      if (hidden[h] > 0) out += `<rect x="${x}" y="${y(r.sales[h] + hidden[h])}" width="${bw}" height="${y(r.sales[h]) - y(r.sales[h] + hidden[h])}" fill="var(--sticker)" stroke="var(--ink)" stroke-width="1"/>`;
    }
    if (h % 3 === 0) out += `<text x="${m.l + step * (h + 0.5)}" y="${height - 8}" text-anchor="middle">${h}:00</text>`;
  }
  out += `<line class="axis" x1="${m.l}" x2="${w - m.r}" y1="${height - m.b}" y2="${height - m.b}"/></svg>`;
  $("#replay-chart").innerHTML = out;
  const miss = Math.max(r.demand - sold, 0);
  $("#replay-say").innerHTML = `<span class="key uz" style="margin-left:0"></span>sold <span class="key" style="background:var(--sticker);outline:1px solid var(--ink);margin-left:1rem"></span>estimated demand the till never saw<span class="unit">The till recorded <strong>${num(sold)}</strong> units. Estimated demand was <strong>${num(r.demand)}</strong>, so <strong>${pct(miss / r.demand)}</strong> of that day's demand is missing from the sales record.</span>`;
}

function play() {
  clearInterval(state.timer);
  if (still) {
    state.shown = 24;
    return renderReplay();
  }
  state.shown = 0;
  state.timer = setInterval(() => {
    state.shown += 1;
    renderReplay();
    if (state.shown >= 24) clearInterval(state.timer);
  }, 130);
}

/* ---------- evidence ---------- */

function renderEvidence() {
  const r = state.results;
  const span = (x) => `${dayName(x.first_day).slice(4)} to ${dayName(x.last_day).slice(4)} 2024`;
  const pair = (v, ci) => v.map((x, i) => `${pct(x, 1)}${ci ? ` <small>${pct(ci[i][0], 1)} to ${pct(ci[i][1], 1)}</small>` : ""}`);
  const row = (name, x) => {
    const s = pair(x.vs_strongest, x.vs_strongest_ci);
    const u = pair(x.vs_rule);
    return `<tr><td>${name}<small>${span(x)}</small></td><td>${num(x.rows, 0)}</td><td>${s[0]}</td><td>${s[1]}</td><td>${u[0]}</td><td>${u[1]}</td></tr>`;
  };
  $("#evidence").innerHTML = `<thead><tr><th>Where it was measured</th><th>Product-days scored</th><th>Less unsold than the strongest baseline, serving 90%</th><th>serving 95%</th><th>Less unsold than the 7-day rule, serving 90%</th><th>serving 95%</th></tr></thead><tbody>${
    row("Official evaluation week, all 898 stores", r.official) + row("An earlier two-week window", r.holdout) + row(`${r.new_store.stores} stores the model never saw, no store or product ids`, r.new_store)
  }</tbody>`;
  const sh = r.official.shelf;
  const seen = r.official.observed;
  const blind = r.ablation;
  const gap = (x) => `${pct(Math.abs(x), 1)} ${x < 0 ? "more" : "less"}`;
  $("#notes").innerHTML = `
    <div><h3>Where nothing had to be estimated</h3><p>On days without a stockout the till recorded all the demand. On those ${num(seen.rows, 0)} product-days of the official week, UnsoldZero left ${gap(seen.vs_strongest[0])} unsold than the strongest baseline serving 90% of demand, and ${gap(seen.vs_strongest[1])} serving 95%. Those days are a selected sample, the ones where demand stayed below stock, so this is a cross-check, not the headline.</p></div>
    <div><h3>What reading the stock status adds</h3><p>The same model was fitted again on recorded sales, with no stock status at all. Serving 90% of demand, UnsoldZero left ${gap(blind.vs_blind[0])} unsold than that blind twin${
      blind.vs_blind[1] == null ? `. The twin never reached 95%: it topped out at ${pct(blind.blind_top_fill, 1)}.` : `, and ${gap(blind.vs_blind[1])} serving 95%.`
    }</p></div>
    ${r.pilot ? `<div><h3>How a store would confirm it</h3><p>Split a store's fresh products at random: half ordered by UnsoldZero, half by the current rule, for one week, at the same availability. Replaying that design on the official week's records, ${r.pilot.ma7.stores} stores confirm the gain over the 7-day rule in ${pct(r.pilot.ma7.power, 0)} of simulated pilots, and ${r.pilot.ma7_safety_recovered.stores} stores confirm it over the strongest rule in ${pct(r.pilot.ma7_safety_recovered.power, 0)}. <a href="pilot_log_template.csv" download>Daily log template</a>.</p></div>` : ""}
    <div><h3>If food lasts longer than a day</h3><p>The dataset has no shelf life per product, so orders were replayed with stock lasting 1, 2 and 3 days. Serving 90% of demand, the gap to the strongest baseline was ${pct(sh["1"][0], 1)}, ${pct(sh["2"][0], 1)} and ${pct(sh["3"][0], 1)}.</p></div>
    <div><h3>Checking the sold-out estimate</h3><p>${pct(r.official.stockout_day_share)} of product-days had a stockout. Hiding hours of stockout-free days with real stockout patterns, recorded sales fell ${pct(-r.official.recorded_bias)} short of the truth. The estimate was off by ${pct(Math.abs(r.official.recovered_bias), 1)}.</p></div>
    <div><h3>What these numbers are not</h3><ul><li>Not a field trial: real demand records, replayed with different orders.</li><li>Demand on sold-out days is an estimate; ${pct(r.official.unrecoverable_day_share, 1)} of days could not be estimated and are left out.</li><li>One retailer in one country, and sales are normalised, so results are shares, not kilograms.</li></ul></div>`;
}

/* ---------- uploads ---------- */

function sampleCsv() {
  const s = state.demo.stores[0];
  const lines = ["date,product,sold,sold_out_hour,discount,holiday,promo"];
  for (const x of s.series) {
    s.dates.forEach((d, i) => lines.push([d, `product-${x.product}`, x.sold[i], x.oos[i] ? 22 - x.oos[i] : "", x.discount[i], x.holiday[i], x.activity[i]].join(",")));
  }
  return lines.join("\n");
}

function readCsv(text, what, sample = false) {
  const msg = $("#upload-msg");
  msg.className = "";
  try {
    const store = uz.parseCsv(text, state.model);
    if (store.dates.length <= uz.HISTORY) throw new Error(`this file covers ${store.dates.length} days. Add more history: 29 days or more are needed.`);
    store.sample = sample;
    state.upload = store;
    selectStore(store);
    msg.className = "ok";
    msg.textContent = `Loaded ${what}: ${store.series.length} products over ${store.dates.length} days. The order sheet above now shows this store.`;
    $("#order").scrollIntoView();
  } catch (e) {
    msg.textContent = `Could not read the file: ${e.message}`;
  }
}

/* ---------- wiring ---------- */

function update() {
  const n = count();
  state.bt = uz.backtest(state.model, state.level, state.store, n - state.span, n);
  renderSheet();
  renderProof();
  state.shown = 24;
  renderReplay();
}

async function start() {
  const get = (f) => fetch(`data/${f}`).then((r) => (r.ok ? r.json() : Promise.reject(new Error(f))));
  try {
    [state.model, state.demo, state.results] = await Promise.all([get("model.json"), get("demo.json"), get("results.json")]);
  } catch (e) {
    $("#claim").textContent = `Could not load ${e.message}. Serve this folder over HTTP, for example with "python -m http.server" inside docs/.`;
    return;
  }
  const ns = state.results.new_store;
  $("#claim").innerHTML = `UnsoldZero reads a store's sales history and writes tomorrow's order for every fresh product. On ${ns.stores} stores it had never seen, it left ${pct(ns.vs_strongest[0])} less food unsold than the strongest baseline we could build, while serving the same share of demand.`;
  fillLevels();
  renderEvidence();
  $("#store").addEventListener("change", (e) => selectStore([...state.demo.stores, state.upload][Number(e.target.value)]));
  $("#day").addEventListener("change", (e) => ((state.t = Number(e.target.value)), renderSheet()));
  $("#levels").addEventListener("change", (e) => ((state.level = Number(e.target.value)), update()));
  $("#cost-form").addEventListener("submit", applyCosts);
  $("#more").addEventListener("click", () => ((state.all = !state.all), renderSheet()));
  $("#save").addEventListener("click", saveSheet);
  $("#windows").addEventListener("click", (e) => {
    const span = Number(e.target.dataset.span);
    if (!span) return;
    state.span = span;
    for (const b of $("#windows").children) b.setAttribute("aria-pressed", String(b === e.target));
    update();
  });
  $("#replay-pick").addEventListener("change", () => ((state.shown = 24), renderReplay()));
  $("#play").addEventListener("click", play);
  $("#sample").addEventListener("click", () => readCsv(sampleCsv(), "the sample file", true));
  $("#file").addEventListener("change", async (e) => e.target.files[0] && readCsv(await e.target.files[0].text(), "your file"));
  selectStore(state.demo.stores[0]);
}

start();
