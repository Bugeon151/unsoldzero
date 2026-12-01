// Cross-language check: recompute features, orders and a store backtest from a fixture
// written by the Python tests and compare with the Python values.
import { readFileSync } from "node:fs";
import {
  backtest, features, levelForCosts, order, parseCsv, planOf, promoAware, recoverDaily, splitCsv,
} from "../uz.js";

const fx = JSON.parse(readFileSync(process.argv[2], "utf8"));
const { model, store, expect } = fx;
const fail = (msg) => {
  console.error(msg);
  process.exit(1);
};
const rel = (a, b) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-9);

let worstFeature = 0;
let close = 0;
for (const e of expect.rows) {
  const s = store.series[e.series];
  const plan = planOf(s, e.t, store.dates[e.t]);
  const { x, scale } = features(s, e.t, model.eps, plan);
  if (rel(scale, e.scale) > 1e-6) fail(`scale ${scale} != ${e.scale}`);
  x.forEach((v, i) => {
    const d = Math.abs(v - e.x[i]) / Math.max(Math.abs(e.x[i]), 1);
    worstFeature = Math.max(worstFeature, d);
  });
  if (rel(promoAware(s, e.t, plan.discount), e.promo) > 1e-5 && Math.abs(promoAware(s, e.t, plan.discount) - e.promo) > 1e-6)
    fail(`promoAware ${promoAware(s, e.t, plan.discount)} != ${e.promo}`);
  const q = order(model.models[e.level].trees, s, e.t, model.eps, plan);
  if (rel(q, e.order) < 1e-4 || Math.abs(q - e.order) < 1e-7) close++;
}
if (worstFeature > 1e-5) fail(`feature mismatch ${worstFeature}`);
const share = close / expect.rows.length;
if (share < 0.99) fail(`only ${share} of orders match`);

const bt = backtest(model, expect.backtest.level, store, expect.backtest.from, expect.backtest.to);
for (const key of ["demand", "fill"]) {
  if (rel(bt.totals[key], expect.backtest[key]) > 1e-3) fail(`backtest ${key} ${bt.totals[key]}`);
}
if (rel(bt.totals.uz.unsold, expect.backtest.unsold) > 5e-3) fail(`unsold ${bt.totals.uz.unsold}`);
if (Math.abs(bt.totals.ruleFill - bt.totals.fill) > 1e-6) fail("rule not matched on fill");
if (Math.abs(bt.promo.fill - bt.totals.fill) > 1e-6) fail("promo rule not matched on fill");
if (!["rule", "promo"].includes(bt.better)) fail("better");

const r = recoverDaily(6, 14, { window: [6, 22], profile: new Array(16).fill(1 / 16), floor: 0.2 });
if (rel(r.demand, 12) > 1e-9 || r.oos !== 8) fail("recoverDaily");
const none = recoverDaily(1, 7, { window: [6, 22], profile: new Array(16).fill(1 / 16), floor: 0.2 });
if (none.demand !== null) fail("recoverDaily floor");
const csv = "date,product,sold,sold_out_hour\n2024-01-01,bread,5,\n2024-01-03,bread,6,14\n";
const up = parseCsv(csv, { window: [6, 22], profile: new Array(16).fill(1 / 16), floor: 0.2 });
if (up.dates.length !== 3 || up.series[0].sold[1] !== 0 || rel(up.series[0].demand[2], 12) > 1e-9)
  fail("parseCsv");

// sheets as real tools export them: byte-order mark, quoted names, other separators and
// date styles, renamed columns, several rows for one product and day
const flat = { window: [6, 22], profile: new Array(16).fill(1 / 16), floor: 0.2 };
const messy = parseCsv(
  '\uFEFFDay;Item;Units;Sold Out Hour;Discount\r\n2024/1/1;"Rye, dark";2,5;;0,8\r\n\r\n2024.01.01;"Rye, dark";1,5;14;\r\n2024-01-02;"Say ""hi""";4;;\r\n',
  flat,
);
const rye = messy.series.find((x) => x.product === "Rye, dark");
if (messy.dates.join() !== "2024-01-01,2024-01-02" || messy.series.length !== 2) fail("parseCsv shape");
if (!rye || rye.sold[0] !== 4 || rye.oos[0] !== 8 || rel(rye.demand[0], 8) > 1e-9 || rye.discount[0] !== 0.8)
  fail(`parseCsv merge ${JSON.stringify(rye)}`);
if (!messy.series.some((x) => x.product === 'Say "hi"' && x.sold[1] === 4)) fail("parseCsv quotes");
if (splitCsv("a\tb\n1\t2").sep !== "\t") fail("splitCsv tab");
const refuses = (text, word) => {
  try {
    parseCsv(text, flat);
  } catch (e) {
    return e.message.includes(word);
  }
  return false;
};
if (!refuses("date,product,sold\n11/02/2026,bread,3", "date")) fail("parseCsv accepts an ambiguous date");
if (!refuses("date,product,sold\n2026-02-30,bread,3", "date")) fail("parseCsv accepts 30 February");
if (!refuses("date,product,sold\n2026-02-03,bread,-1", "sold")) fail("parseCsv accepts negative sales");
if (!refuses("date,product,sold,discount\n2026-02-03,bread,1,20", "discount")) fail("parseCsv accepts 20 as a discount");
if (!refuses("date,product,sold,sold_out_hour\n2026-02-03,bread,1,31", "hour")) fail("parseCsv accepts hour 31");
if (!refuses("date,product,sold\n2020-01-01,bread,1\n2026-01-01,bread,1", "spans")) fail("parseCsv accepts six years");
if (!refuses("date,item\n2026-02-03,bread", "missing column: sold")) fail("parseCsv missing column");
if (!refuses("date,product,sold\n", "no rows")) fail("parseCsv empty");

const lv = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95].map((q) => ({ q }));
const mid = levelForCosts(lv, 3, 1.2, 0.3); // ratio 0.667 -> 0.7
if (mid.index !== 2 || mid.clamped || rel(mid.ratio, 1.8 / 2.7) > 1e-12) fail("levelForCosts mid");
const low = levelForCosts(lv, 1, 0.8, 0); // ratio 0.2 -> lowest level, clamped
if (low.index !== 0 || !low.clamped) fail("levelForCosts low");
const high = levelForCosts(lv, 10, 0.2, 0); // ratio 0.98 -> highest level, clamped
if (high.index !== 6 || !high.clamped) fail("levelForCosts high");
for (const bad of [[1, 1, 0], [1, 2, 0], [1, 0.5, 0.5], [1, 0.5, -1], [NaN, 0.5, 0]])
  if (levelForCosts(lv, ...bad) !== null) fail(`levelForCosts accepts ${bad}`);

console.log(JSON.stringify({ rows: expect.rows.length, worstFeature, orderMatch: share,
  uzUnsold: bt.totals.uz.unsold, ruleUnsold: bt.totals.rule.unsold, promoUnsold: bt.totals.promo.unsold, k: bt.k }));
