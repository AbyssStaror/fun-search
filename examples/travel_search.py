"""Travel Search MVP for Days 1–8. Run from the repository root."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import hypot, isfinite, log, log1p
from pathlib import Path
import re
import unicodedata


CATALOG_PATH = Path(__file__).resolve().parents[1] / "docs/assets/data/catalog.json"


def load_catalog(path=CATALOG_PATH):
    return json.loads(path.read_text(encoding="utf-8"))


def build_index(products):
    postings = defaultdict(dict)
    for product in products:
        for term, count in Counter(product["tokens"]).items():
            postings[term][product["id"]] = count
    return dict(postings)


def boolean_search(postings, terms, *, require_all=True):
    lists = [set(postings.get(term, {})) for term in dict.fromkeys(terms)]
    if not lists:
        return []
    candidates = set.intersection(*lists) if require_all else set.union(*lists)
    return sorted(candidates)


def normalize(text):
    return unicodedata.normalize("NFKC", text).lower()


def tokenize(text, vocabulary):
    vocabulary = set(vocabulary)
    max_length = max(map(len, vocabulary), default=1)
    tokens = []
    for segment in re.findall(r"[\u3400-\u9fff]+|[^\W_\u3400-\u9fff]+", normalize(text)):
        if not "\u3400" <= segment[0] <= "\u9fff":
            tokens.append(segment)
            continue
        start = 0
        while start < len(segment):
            for end in range(min(start + max_length, len(segment)), start, -1):
                if segment[start:end] in vocabulary:
                    break
            tokens.append(segment[start:end])
            start = end
    return tokens


def rank_lexical(products, terms, method="bm25", *, k1=1.2, b=0.75):
    if method not in {"tfidf", "bm25"}:
        raise ValueError(f"Unknown scoring method: {method}")
    if not isfinite(k1) or k1 < 0 or not 0 <= b <= 1:
        raise ValueError("BM25 requires finite k1 >= 0 and 0 <= b <= 1")
    n = len(products)
    if not n:
        return []
    lengths = {product["id"]: len(product["tokens"]) for product in products}
    avg_length = sum(lengths.values()) / n
    postings = build_index(products)
    scores = Counter()
    for term in dict.fromkeys(terms):
        matches = postings.get(term, {})
        df = len(matches)
        if not df:
            continue
        for doc_id, tf in matches.items():
            if method == "tfidf":
                scores[doc_id] += tf * (log((n + 1) / (df + 1)) + 1)
            else:
                idf = log1p((n - df + 0.5) / (df + 0.5))
                norm = 1 - b + b * lengths[doc_id] / avg_length
                scores[doc_id] += idf * tf * (k1 + 1) / (tf + k1 * norm)
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))


@dataclass(frozen=True)
class Mention:
    label: str
    text: str
    start: int
    end: int


MENTION_LABELS = {
    "杭州": "CITY", "苏州": "CITY", "惠州": "CITY",
    "西湖": "POI", "灵隐寺": "POI", "太湖": "POI",
    "酒店": "TYPE", "门票": "TYPE",
}
MENTION_PATTERN = re.compile("|".join(map(re.escape, sorted(MENTION_LABELS, key=len, reverse=True))))
ENTITIES = {
    "西湖": (("poi:hz-west-lake", "杭州"), ("poi:hzou-west-lake", "惠州")),
    "灵隐寺": (("poi:lingyin", "杭州"),),
    "太湖": (("poi:taihu", None),),
}
MAX_PRICE = re.compile(r"(?<!\d)(\d{1,5})\s*元\s*以内|不超过\s*(\d{1,5})\s*元")


def find_mentions(text):
    return [
        Mention(MENTION_LABELS[match.group()], match.group(), *match.span())
        for match in MENTION_PATTERN.finditer(normalize(text))
    ]


def link_poi(mention, city=None):
    candidates = ENTITIES.get(mention, ())
    if city:
        candidates = [candidate for candidate in candidates if candidate[1] in (None, city)]
    return candidates[0][0] if len(candidates) == 1 else None


@dataclass(frozen=True)
class Constraints:
    city: str | None = None
    kind: str | None = None
    max_price: int | None = None
    refundable: bool | None = None

    def allows(self, product):
        return (
            (self.city is None or product["city"] == self.city)
            and (self.kind is None or product["kind"] == self.kind)
            and (self.max_price is None or product["price_cny"] <= self.max_price)
            and (self.refundable is None or product["refundable"] == self.refundable)
        )


def extract_constraints(text):
    normalized = normalize(text)
    mentions = find_mentions(normalized)
    cities = {mention.text for mention in mentions if mention.label == "CITY"}
    kinds = {mention.text for mention in mentions if mention.label == "TYPE"}
    prices = [int(match.group(1) or match.group(2)) for match in MAX_PRICE.finditer(normalized)]
    return Constraints(
        city=next(iter(cities)) if len(cities) == 1 else None,
        kind=next(iter(kinds)) if len(kinds) == 1 else None,
        max_price=prices[0] if len(prices) == 1 else None,
        refundable=True if re.search(r"(?:必须|只要)\s*可退款", normalized) else None,
    )


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def cosine(left, right):
    if len(left) != len(right) or not left:
        raise ValueError("Cosine requires two nonempty vectors of equal dimension")
    if not all(isfinite(value) for vector in (left, right) for value in vector):
        raise ValueError("Cosine requires finite components")
    left_norm, right_norm = hypot(*left), hypot(*right)
    if left_norm == 0 or right_norm == 0:
        return None
    score = dot([v / left_norm for v in left], [v / right_norm for v in right])
    return min(1.0, max(-1.0, score))


def query_tower(text):
    stay = float(any(term in text for term in ("住宿", "酒店", "客房")))
    family = float(any(term in text for term in ("亲子", "带娃")))
    ticket = float("门票" in text)
    return (stay, 0.8 * family, ticket)


def item_tower(product):
    stay = float(product["kind"] == "酒店")
    family = float("亲子" in product["tokens"])
    ticket = float(product["kind"] == "门票")
    return (0.9 * stay, family, 1.1 * ticket)


def rank_dense(query_vector, item_vectors):
    scores = []
    for doc_id, vector in item_vectors.items():
        score = cosine(query_vector, vector)
        if score is not None:
            scores.append((doc_id, score))
    return sorted(scores, key=lambda row: (-row[1], row[0]))


def search(products, query, method="bm25", top_k=3):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    constraints = extract_constraints(query)
    if method == "dual":
        ranked = rank_dense(query_tower(normalize(query)), {
            product["id"]: item_tower(product) for product in products
        })
    else:
        terms = tokenize(query, build_index(products))
        ranked = rank_lexical(products, terms, method)
    eligible = {product["id"] for product in products if constraints.allows(product)}
    return [(doc_id, score) for doc_id, score in ranked if doc_id in eligible][:top_k]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="查询，例如：杭州酒店 700元以内")
    parser.add_argument("--method", choices=("tfidf", "bm25", "dual"), default="bm25")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    catalog = load_catalog()
    titles = {product["id"]: product["title"] for product in catalog}
    hits = search(catalog, args.query, args.method, args.top_k)
    if not hits:
        print("无匹配商品")
    for doc_id, score in hits:
        print(f"{doc_id}  {score:.4f}  {titles[doc_id]}")


if __name__ == "__main__":
    main()
