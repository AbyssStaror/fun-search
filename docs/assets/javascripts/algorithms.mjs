const han = /^[\u3400-\u9fff]/u;

export function tokenize(query, vocabulary) {
  const words = new Set(vocabulary);
  const longest = Math.max(1, ...Array.from(words, word => word.length));
  const segments = query.normalize("NFKC").toLowerCase().match(
    /[\u3400-\u9fff]+|(?:(?![\u3400-\u9fff])[\p{L}\p{N}])+/gu,
  ) ?? [];
  const tokens = [];

  for (const segment of segments) {
    if (!han.test(segment)) {
      tokens.push(segment);
      continue;
    }
    let start = 0;
    while (start < segment.length) {
      let end = Math.min(start + longest, segment.length);
      while (end > start + 1 && !words.has(segment.slice(start, end))) {
        end -= 1;
      }
      tokens.push(segment.slice(start, end));
      start = end;
    }
  }
  return tokens;
}

export function rankLexical(products, query, method, { k1 = 1.2, b = 0.75 } = {}) {
  if (!["tfidf", "bm25"].includes(method)) {
    throw new RangeError("Unknown lexical ranking method");
  }
  if (!Number.isFinite(k1) || k1 < 0 || !(0 <= b && b <= 1)) {
    throw new RangeError("BM25 requires finite k1 >= 0 and 0 <= b <= 1");
  }

  const documents = products.map(product => {
    const counts = new Map();
    for (const term of product.tokens) {
      counts.set(term, (counts.get(term) ?? 0) + 1);
    }
    return { product, counts };
  });
  const vocabulary = new Set(documents.flatMap(document => [...document.counts.keys()]));
  const tokens = [...new Set(tokenize(query, vocabulary))];
  const n = documents.length;
  const average = n ? products.reduce((sum, item) => sum + item.tokens.length, 0) / n : 0;
  const stats = tokens.filter(term => vocabulary.has(term)).map(term => {
    const df = documents.filter(document => document.counts.has(term)).length;
    const idf = method === "tfidf"
      ? 1 + Math.log((n + 1) / (df + 1))
      : Math.log1p((n - df + 0.5) / (df + 0.5));
    return { term, df, idf };
  });

  const rows = documents.map(({ product, counts }) => {
    const contributions = stats.map(({ term, df, idf }) => {
      const tf = counts.get(term) ?? 0;
      let score = tf * idf;
      if (method === "bm25" && tf > 0) {
        const norm = 1 - b + b * product.tokens.length / average;
        score = idf * tf * (k1 + 1) / (tf + k1 * norm);
      }
      return { term, df, idf, tf, score };
    });
    return {
      product,
      contributions,
      score: contributions.reduce((sum, contribution) => sum + contribution.score, 0),
    };
  }).sort((a, b) => b.score - a.score || a.product.id.localeCompare(b.product.id, "en"));
  return { tokens, rows, unknown: tokens.filter(term => !vocabulary.has(term)), average };
}

export function dot(left, right) {
  return left.reduce((sum, value, index) => sum + value * right[index], 0);
}

export function cosine(left, right) {
  if (left.length === 0 || left.length !== right.length) {
    throw new RangeError("Cosine requires nonempty vectors of equal dimension");
  }
  if (![...left, ...right].every(Number.isFinite)) {
    throw new RangeError("Cosine requires finite components");
  }
  const leftNorm = Math.hypot(...left);
  const rightNorm = Math.hypot(...right);
  if (leftNorm === 0 || rightNorm === 0) {
    return null;
  }
  const score = dot(left.map(value => value / leftNorm), right.map(value => value / rightNorm));
  return Math.max(-1, Math.min(1, score));
}
