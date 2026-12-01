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
 * Replay days [from, to) of a store. UnsoldZero orders at the chosen level; the 7-day
 * average rule is scaled by one multiplier, found by bisection, so that it serves the
 * same share of demand. Days without a demand value are skipped.
 */
export function backtest(model, level, store, from, to) {
  const trees = model.models[level].trees;
  const n = to - from;
  const day = () => new Float64Array(n);
  const uz = { order: day(), unsold: day(), lost: day() };
  const rule = { order: day(), unsold: day(), lost: day() };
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
      pairs.push([i, sevenDayAverage(s, t), d]);
    }
  }
  const sum = (a) => a.reduce((x, y) => x + y, 0);
  const total = sum(demand);
  const fill = 1 - sum(uz.lost) / total;
  const fillAt = (k) => 1 - pairs.reduce((x, [, b, d]) => x + Math.max(d - k * b, 0), 0) / total;
  let lo = 0.1;
  let hi = 20;
  for (let i = 0; i < 60; i++) {
    const k = (lo + hi) / 2;
    if (fillAt(k) < fill) lo = k;
    else hi = k;
  }
  const k = (lo + hi) / 2;
  for (const [i, b, d] of pairs) {
    rule.order[i] += k * b;
    rule.unsold[i] += Math.max(k * b - d, 0);
    rule.lost[i] += Math.max(d - k * b, 0);
  }
  const tot = (p) => ({ order: sum(p.order), unsold: sum(p.unsold), lost: sum(p.lost) });
  return {
    dates: store.dates.slice(from, to),
    demand,
    uz,
    rule,
    k,
    days: pairs.length,
    totals: { demand: total, fill, uz: tot(uz), rule: tot(rule), ruleFill: fillAt(k) },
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

/** Parse an upload: columns date, product, sold and optional sold_out_hour, discount,
 * holiday, promo. Returns a store in the demo format; missing days count as zero sales. */
export function parseCsv(text, model) {
  const rows = text.trim().split(/\r?\n/).map((r) => r.split(",").map((c) => c.trim()));
  const head = rows.shift().map((h) => h.toLowerCase());
  const col = (name) => head.indexOf(name);
  const need = ["date", "product", "sold"].filter((c) => col(c) < 0);
  if (need.length) throw new Error(`missing column: ${need.join(", ")}`);
  const dates = [...new Set(rows.map((r) => r[col("date")]))].sort();
  const full = [];
  for (let d = dates[0]; d <= dates[dates.length - 1]; d = addDays(d, 1)) full.push(d);
  const index = new Map(full.map((d, i) => [d, i]));
  const byProduct = new Map();
  const num = (r, name, fallback) => {
    const v = col(name) < 0 ? "" : r[col(name)];
    return v === "" || v == null ? fallback : Number(v);
  };
  for (const r of rows) {
    const name = r[col("product")];
    if (!byProduct.has(name)) {
      const zeros = () => full.map(() => 0);
      byProduct.set(name, {
        product: name,
        sold: zeros(),
        demand: zeros(),
        oos: zeros(),
        discount: full.map(() => 1),
        holiday: zeros(),
        activity: zeros(),
      });
    }
    const s = byProduct.get(name);
    const i = index.get(r[col("date")]);
    const sold = num(r, "sold", 0);
    if (!Number.isFinite(sold) || sold < 0) throw new Error(`bad sold value for ${name}`);
    const rec = recoverDaily(sold, num(r, "sold_out_hour", null), model);
    s.sold[i] = sold;
    s.demand[i] = rec.demand;
    s.oos[i] = rec.oos;
    s.discount[i] = num(r, "discount", 1);
    s.holiday[i] = num(r, "holiday", 0);
    s.activity[i] = num(r, "promo", 0);
  }
  return { store: "upload", dates: full, series: [...byProduct.values()], replay: [] };
}
