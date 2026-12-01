// UnsoldZero core for the browser and Node: tree evaluation, features, demand recovery
// and the per-store backtest. Mirrors src/uz (features.py, recovery.py, backtest.py).

export const HISTORY = 28;

/** Sum of leaf values over flattened trees; a row goes left when value <= threshold. */
export function score(trees, x) {
  let s = 0;
  for (const tr of trees) {
    let n = tr.f.length ? 0 : -1;
    while (n >= 0) n = x[tr.f[n]] <= tr.t[n] ? tr.l[n] : tr.r[n];
    s += tr.v[~n];
  }
  return s;
}

const mean = (a, from, to) => {
  let s = 0;
  for (let i = from; i < to; i++) s += a[i];
  return s / (to - from);
};

const std = (a, from, to) => {
  const m = mean(a, from, to);
  let s = 0;
  for (let i = from; i < to; i++) s += (a[i] - m) ** 2;
  return Math.sqrt(s / (to - from - 1));
};

/** ISO weekday, Monday = 1 ... Sunday = 7. */
export function weekday(iso) {
  const d = new Date(iso + "T00:00:00Z").getUTCDay();
  return d === 0 ? 7 : d;
}

export function addDays(iso, n) {
  const d = new Date(iso + "T00:00:00Z");
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}

/** Best demand estimate per day: recovered demand where known, else recorded sales. */
export function best(s) {
  return s.best ?? (s.best = s.sold.map((v, i) => s.demand[i] ?? v));
}

/**
 * Features for ordering on day index t (needs t >= HISTORY), from days before t only.
 * plan = {date, discount, holiday, activity} is what the store knows about day t.
 */
export function features(s, t, eps, plan) {
  const b = best(s);
  const scale = mean(b, t - 28, t) + eps;
  const x = new Float32Array(16);
  x[0] = b[t - 1] / scale;
  x[1] = b[t - 7] / scale;
  x[2] = b[t - 14] / scale;
  x[3] = mean(b, t - 7, t) / scale;
  x[4] = mean(b, t - 14, t) / scale;
  x[5] = (b[t - 7] + b[t - 14] + b[t - 21] + b[t - 28]) / 4 / scale;
  x[6] = std(b, t - 14, t) / scale;
  x[7] = mean(s.sold, t - 7, t) / scale;
  x[8] = Math.log(scale);
  x[9] = s.oos[t - 1];
  x[10] = mean(s.oos, t - 7, t);
  x[11] = mean(s.discount, t - 7, t);
  x[12] = weekday(plan.date);
  x[13] = plan.discount;
  x[14] = plan.holiday;
  x[15] = plan.activity;
  return { x, scale };
}

/** What the series itself recorded for day t, used as the plan when replaying history. */
export function planOf(s, t, date) {
  return { date, discount: s.discount[t], holiday: s.holiday[t], activity: s.activity[t] };
}

export function order(trees, s, t, eps, plan) {
  const { x, scale } = features(s, t, eps, plan);
  return Math.max(score(trees, x), 0) * scale;
}

/** The store heuristic: average recorded sales of the previous seven days. */
export function sevenDayAverage(s, t) {
  return mean(s.sold, t - 7, t);
}

/**
 * Promotion-aware store rule: average recorded sales on the days of the last 28 that were
 * like the order day (discounted if it is discounted, regular if not); the plain 28-day
 * average when there were none.
 */
export function promoAware(s, t, discount) {
  const promo = discount < 0.999;
  let sum = 0;
  let n = 0;
  for (let i = t - 28; i < t; i++) {
    if (s.discount[i] < 0.999 === promo) {
      sum += s.sold[i];
      n += 1;
    }
  }
  return n ? sum / n : mean(s.sold, t - 28, t);
}

/**
 * Daily-level demand recovery for uploads: sales up to the sold-out hour divided by the
 * share of the intraday profile before it. Returns demand null when too little was seen.
 */
export function recoverDaily(sold, soldOutHour, model) {
  if (soldOutHour == null || Number.isNaN(soldOutHour)) return { demand: sold, oos: 0 };
  const [a, b] = model.window;
  const h = Math.min(Math.max(Math.floor(soldOutHour), a), b);
  if (h >= b) return { demand: sold, oos: 0 };
  let share = 0;
  for (let i = a; i < h; i++) share += model.profile[i - a];
  return { demand: share >= model.floor ? Math.max(sold / share, sold) : null, oos: b - h };
}

/**
 * Replay days [from, to) of a store. UnsoldZero orders at the chosen level. Two store rules
 * (7-day average, promotion-aware) are each scaled by one multiplier, found by bisection,
 * so that they serve the same share of demand. Days without a demand value are skipped.
 * `rule` is the 7-day average; `better` names the rule that left less unsold.
 */
export function backtest(model, level, store, from, to) {
  const trees = model.models[level].trees;
  const n = to - from;
  const day = () => new Float64Array(n);
  const blank = () => ({ order: day(), unsold: day(), lost: day() });
  const uz = blank();
  const demand = day();
  const pairs = [];
  for (const s of store.series) {
    for (let t = Math.max(from, HISTORY); t < to; t++) {
      const d = s.demand[t];
      if (d == null) continue;
      const q = order(trees, s, t, model.eps, planOf(s, t, store.dates[t]));
      const i = t - from;
      demand[i] += d;
      uz.order[i] += q;
      uz.unsold[i] += Math.max(q - d, 0);
      uz.lost[i] += Math.max(d - q, 0);
      pairs.push([i, d, sevenDayAverage(s, t), promoAware(s, t, s.discount[t])]);
    }
  }
  const sum = (a) => a.reduce((x, y) => x + y, 0);
  const total = sum(demand);
  const fill = 1 - sum(uz.lost) / total;
  const tot = (p) => ({ order: sum(p.order), unsold: sum(p.unsold), lost: sum(p.lost) });
  const scaled = (col) => {
    const fillAt = (k) => 1 - pairs.reduce((x, p) => x + Math.max(p[1] - k * p[col], 0), 0) / total;
    let lo = 0.1;
    let hi = 20;
    for (let i = 0; i < 60; i++) {
      const k = (lo + hi) / 2;
      if (fillAt(k) < fill) lo = k;
      else hi = k;
    }
    const k = (lo + hi) / 2;
    const out = blank();
    for (const p of pairs) {
      out.order[p[0]] += k * p[col];
      out.unsold[p[0]] += Math.max(k * p[col] - p[1], 0);
      out.lost[p[0]] += Math.max(p[1] - k * p[col], 0);
    }
    return { ...out, k, fill: fillAt(k), totals: tot(out) };
  };
  const rule = scaled(2);
  const promo = scaled(3);
  return {
    dates: store.dates.slice(from, to),
    demand,
    uz,
    rule,
    promo,
    better: promo.totals.unsold < rule.totals.unsold ? "promo" : "rule",
    k: rule.k,
    days: pairs.length,
    totals: { demand: total, fill, uz: tot(uz), rule: rule.totals, promo: promo.totals, ruleFill: rule.fill },
  };
}

/**
 * Level whose quantile is closest to the newsvendor critical ratio
 * (price - cost) / (price - salvage): the share of days on which ordering one more unit
 * pays off. Returns null for costs that make no sense. `clamped` says the ratio fell
 * outside the quantiles the model was fitted for.
 */
export function levelForCosts(levels, price, cost, salvage = 0) {
  if (![price, cost, salvage].every(Number.isFinite)) return null;
  if (!(price > cost && cost > salvage && salvage >= 0)) return null;
  const ratio = (price - cost) / (price - salvage);
  let index = 0;
  levels.forEach((lv, i) => {
    if (Math.abs(lv.q - ratio) < Math.abs(levels[index].q - ratio)) index = i;
  });
  const clamped = ratio < levels[0].q || ratio > levels[levels.length - 1].q;
  return { ratio, index, clamped };
}

const COLUMNS = {
  date: ["date", "day"],
  product: ["product", "item", "sku", "name"],
  sold: ["sold", "units", "quantity", "qty", "sales"],
  sold_out_hour: ["sold_out_hour", "soldout_hour", "stockout_hour"],
  discount: ["discount"],
  holiday: ["holiday"],
  promo: ["promo", "promotion"],
};
const MAX_DAYS = 800;

/**
 * Split delimited text into rows of trimmed cells. Handles a byte-order mark, quoted cells
 * with doubled quotes, blank lines, and comma, semicolon or tab as the separator.
 */
export function splitCsv(text) {
  const src = text.replace(/^﻿/, "");
  const first = src.split(/\r?\n/, 1)[0];
  const sep = [";", "\t"].reduce((best, c) => (first.split(c).length > first.split(best).length ? c : best), ",");
  const rows = [];
  let row = [];
  let cell = "";
  let quoted = false;
  const endRow = () => {
    row.push(cell.trim());
    if (row.some((v) => v !== "")) rows.push(row);
    row = [];
    cell = "";
  };
  for (let i = 0; i < src.length; i++) {
    const c = src[i];
    if (quoted) {
      if (c === '"' && src[i + 1] === '"') {
        cell += '"';
        i += 1;
      } else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"') quoted = true;
    else if (c === sep) {
      row.push(cell.trim());
      cell = "";
    } else if (c === "\n" || c === "\r") {
      if (c === "\r" && src[i + 1] === "\n") i += 1;
      endRow();
    } else cell += c;
  }
  endRow();
  return { rows, sep };
}

function isoDate(v) {
  const m = /^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$/.exec(v);
  const iso = m && `${m[1]}-${m[2].padStart(2, "0")}-${m[3].padStart(2, "0")}`;
  if (!iso || Number.isNaN(Date.parse(`${iso}T00:00:00Z`)) || addDays(iso, 0) !== iso)
    throw new Error(`cannot read the date "${v}". Write dates as 2026-11-02.`);
  return iso;
}

/**
 * Read a sales sheet: one row per product per day with date, product and sold, and
 * optionally sold_out_hour, discount, holiday and promo. Rows for the same product and
 * day are added up; days without a row count as zero sales.
 */
export function parseCsv(text, model) {
  const { rows, sep } = splitCsv(text);
  if (rows.length < 2) throw new Error("the file has no rows");
  const head = rows.shift().map((h) => h.toLowerCase().replace(/[\s-]+/g, "_"));
  const at = Object.fromEntries(Object.entries(COLUMNS).map(([k, names]) => [k, head.findIndex((h) => names.includes(h))]));
  const need = ["date", "product", "sold"].filter((c) => at[c] < 0);
  if (need.length) throw new Error(`missing column: ${need.join(", ")}`);
  const num = (r, name) => {
    const v = at[name] < 0 ? "" : (r[at[name]] ?? "");
    return v === "" ? null : Number(sep === ";" ? v.replace(",", ".") : v);
  };
  const days = new Map(); // "product\u0000date" -> merged row
  for (const r of rows) {
    const name = r[at.product] ?? "";
    if (name === "") throw new Error("a row has no product name");
    const date = isoDate(r[at.date] ?? "");
    const sold = num(r, "sold") ?? 0;
    if (!Number.isFinite(sold) || sold < 0) throw new Error(`bad sold value for ${name} on ${date}`);
    const hour = num(r, "sold_out_hour");
    if (hour != null && !(hour >= 0 && hour <= 23)) throw new Error(`sold_out_hour for ${name} on ${date} must be an hour from 0 to 23, or blank`);
    const discount = num(r, "discount");
    if (discount != null && !(discount > 0 && discount <= 1))
      throw new Error(`discount for ${name} on ${date} must be a price factor above 0 and at most 1, such as 0.8 for 20% off`);
    const flags = ["holiday", "promo"].map((c) => num(r, c) ?? 0);
    if (flags.some((f) => f !== 0 && f !== 1)) throw new Error(`holiday and promo for ${name} on ${date} must be 0 or 1`);
    const key = `${name}\u0000${date}`;
    const d = days.get(key) ?? { name, date, sold: 0, hour: null, discount: 1, holiday: 0, promo: 0 };
    d.sold += sold;
    if (hour != null) d.hour = d.hour == null ? hour : Math.min(d.hour, hour);
    if (discount != null) d.discount = discount;
    d.holiday = Math.max(d.holiday, flags[0]);
    d.promo = Math.max(d.promo, flags[1]);
    days.set(key, d);
  }
  const dates = [...new Set([...days.values()].map((d) => d.date))].sort();
  const span = Math.round((Date.parse(dates[dates.length - 1]) - Date.parse(dates[0])) / 864e5) + 1;
  if (span > MAX_DAYS) throw new Error(`the file spans ${span} days, from ${dates[0]} to ${dates[dates.length - 1]}. Keep the most recent ${MAX_DAYS} days or check the dates.`);
  const full = [];
  for (let d = dates[0]; d <= dates[dates.length - 1]; d = addDays(d, 1)) full.push(d);
  const index = new Map(full.map((d, i) => [d, i]));
  const byProduct = new Map();
  for (const d of days.values()) {
    if (!byProduct.has(d.name)) {
      const zeros = () => full.map(() => 0);
      byProduct.set(d.name, {
        product: d.name,
        sold: zeros(),
        demand: zeros(),
        oos: zeros(),
        discount: full.map(() => 1),
        holiday: zeros(),
        activity: zeros(),
      });
    }
    const s = byProduct.get(d.name);
    const i = index.get(d.date);
    const rec = recoverDaily(d.sold, d.hour, model);
    s.sold[i] = d.sold;
    s.demand[i] = rec.demand;
    s.oos[i] = rec.oos;
    s.discount[i] = d.discount;
    s.holiday[i] = d.holiday;
    s.activity[i] = d.promo;
  }
  return { store: "upload", dates: full, series: [...byProduct.values()], replay: [] };
}
