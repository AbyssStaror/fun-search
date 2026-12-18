import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { cosine, rankLexical, tokenize } from "../docs/assets/javascripts/algorithms.mjs";
import { evaluateAttributionRanking, evaluateWindow, rollingSample } from "../docs/assets/javascripts/attribution-labs.mjs";
import { ctrEstimates } from "../docs/assets/javascripts/feature-labs.mjs";

const catalog = JSON.parse(await readFile(new URL("../docs/assets/data/catalog.json", import.meta.url), "utf8"));
const approximate = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-9, String(actual));

test("longest matching handles compact Chinese and fullwidth Latin", () => {
  assert.deepEqual(tokenize("杭州Ｗ１２酒店", ["杭州", "酒店"]), ["杭州", "w12", "酒店"]);
  assert.deepEqual(tokenize("杭州西湖酒店", ["杭州", "西湖", "酒店", "西湖酒店"]), ["杭州", "西湖酒店"]);
});

test("TF-IDF matches hand calculations, ignores unknowns, and de-duplicates query tokens", () => {
  const { rows } = rankLexical(catalog, "西湖 酒店", "tfidf");
  assert.deepEqual(rows.map(row => row.product.id), ["T01", "T03", "T02"]);
  approximate(rows[0].score, 4.268511325463507);
  approximate(rows[1].score, 1.2876820724517808);
  assert.equal(rows[2].score, 0);
  assert.deepEqual(rankLexical(catalog, "西湖 西湖 酒店", "tfidf").rows, rows);
  const unknown = rankLexical(catalog, "滑雪", "tfidf");
  assert.deepEqual(unknown.unknown, ["滑", "雪"]);
  assert.ok(unknown.rows.every(row => row.score === 0));
});

test("BM25 handles length adjustment, frequency saturation, and empty products", () => {
  const { rows, average } = rankLexical(catalog, "西湖酒店", "bm25");
  approximate(average, 14 / 3);
  approximate(rows[0].score, 1.5865102335695824);
  approximate(rows[1].score, 0.42081720292932134);
  const baseline = rankLexical(catalog, "西湖 酒店", "bm25", { b: 0 });
  assert.ok(baseline.rows[1].score > rows[1].score);
  const saturated = rankLexical(catalog, "酒店", "bm25", { k1: 0 });
  assert.equal(saturated.rows[0].score, saturated.rows[1].score);
  assert.equal(saturated.rows[2].score, 0);
  assert.deepEqual(rankLexical([], "酒店", "bm25").rows, []);
  assert.throws(() => rankLexical(catalog, "酒店", "bm25", { b: 1.1 }), RangeError);
});

test("cosine handles orthogonality, scaling, negative scores, and undefined inputs", () => {
  approximate(cosine([0.6, 0.8], [0.8, 0.6]), 0.96);
  assert.equal(cosine([1, 0], [0.5, 0]), 1);
  assert.equal(cosine([1, 0], [0, 1]), 0);
  assert.equal(cosine([1, 0], [-0.5, 0]), -1);
  assert.equal(cosine([0, 0], [1, 0]), null);
  assert.throws(() => cosine([1, 2], [1]), RangeError);
  assert.throws(() => cosine([NaN], [1]), RangeError);
});

test("attribution windows include their boundary and exclude future exposures", () => {
  const hits = evaluateWindow([9, 11, 14, 16, 17], 16, 399, 5);
  assert.deepEqual(hits, {
    matches: [false, true, true, true, false],
    count: 3,
    joinedAmount: 1197,
  });
});

test("attribution metrics handle ties and undefined AUC", () => {
  const ranked = evaluateAttributionRanking([
    { score: .8, label: 1 },
    { score: .9, label: 0 },
    { score: .8, label: 0 },
    { score: .7, label: 0 },
  ], 2);
  approximate(ranked.auc, .5);
  approximate(ranked.ndcg, 1 / Math.log2(3));
  assert.equal(ranked.recall, 1);

  const noPositives = evaluateAttributionRanking([{ score: .5, label: 0 }]);
  assert.deepEqual(noPositives, { positiveCount: 0, auc: null, ndcg: 0, recall: 0 });
});

test("Bayesian smoothing handles sparse observations and a zero-strength prior", () => {
  const sparse = ctrEstimates(1, 1, 0.08, 100);
  assert.equal(sparse.raw, 1);
  approximate(sparse.smoothed, 9 / 101);
  assert.deepEqual(ctrEstimates(0, 0, 0.08, 100), { raw: null, smoothed: 0.08 });
  assert.deepEqual(ctrEstimates(0, 0, 0.08, 0), { raw: null, smoothed: null });
  assert.deepEqual(ctrEstimates(10, 2, 0.08, 0), { raw: 0.2, smoothed: 0.2 });
});

test("rolling sample separates ticket type history and exact item labels", () => {
  const orders = [{ day: 14, item: "A", amount: 200 }, { day: 16, item: "D1", amount: 399 }];
  assert.deepEqual(rollingSample(orders, 16, false, "D1"),
    { count: 1, gmv: 200, label: 1, roles: ["history", "label"] });
  assert.deepEqual(rollingSample(orders, 16, true, "D1"),
    { count: 2, gmv: 599, label: 1, roles: ["history", "leakedLabel"] });
  assert.deepEqual(rollingSample(orders, 16, false, "D2"),
    { count: 1, gmv: 200, label: 0, roles: ["history", "other"] });
});
