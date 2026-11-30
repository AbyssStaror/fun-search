---
lesson:
  day: 4
  status: ready
  minutes: 14
  summary: 理解词频饱和与长度归一化，调节 BM25 的 k1 和 b。
---

# Day 4 · BM25

商品 T01 的标题和卖点共出现两次「酒店」。两次出现能帮助确认品类，但第十次重复的价值会小得多。BM25 让同一词项的新增收益逐渐变小，并考虑长文档本来就更容易出现某个词。

## 业务问题

旅游商品的文本结构差异很大。门票可能只写景点名和适用对象，酒店却有长段设施介绍。直接把这两类文本拼起来比词频，会使长描述有更多获取分数的机会。可以先用 BM25 建立词项召回基线，并按品类和字段检查结果。

## 算法原理

用 $\overline L$ 表示平均文档长度，$L_d$ 表示商品文档的词项数，$f_{t,d}$ 表示词项计数。设 $N$ 为商品数，$\mathrm{df}(t)$ 为文档频率。本课对查询词去重，使用与 Lucene 文档中相同形式的 IDF。

$$
\mathrm{IDF}(t)=\ln\!\left(1+\frac{N-\mathrm{df}(t)+0.5}{\mathrm{df}(t)+0.5}\right),\qquad
K(d)=k_1\left(1-b+b\,\frac{L_d}{\overline L}\right).
$$

$$
s(q,d)=\sum_{t\in U(q):\, f_{t,d}>0}
\mathrm{IDF}(t)\,\frac{f_{t,d}(k_1+1)}{f_{t,d}+K(d)}.
$$

- $b\in[0,1]$ 控制长度调整。$b=0$ 时 $K(d)=k_1$，长度不影响权重。$b=1$ 时 $K(d)$ 随长度比例变化。
- 在固定 $K(d)>0$ 时，$f/(f+K)$ 随词频增加趋向 1，体现饱和。$k_1=0$ 时，所有出现过的词直接贡献其 IDF，无须计算未出现的词。
- 语料全局统计量与分词规则会改变分数。工程实现还可能使用不同的常数、字段统计和索引配置，迁移时通过同一查询、同一语料复核排名。

## 手算示例

词项长度为 5、3、6，$\overline L=14/3$。查询「西湖 酒店」沿用 DF 1、2。取 $k_1=1.2,\ b=0.75$，IDF 分别约为 0.981、0.470。T01 的 $K$ 等于 $1.2(0.25+0.75\times5/(14/3))\approx1.264$。将 $f=1$ 和 $f=2$ 代入后可以算出两个词的得分贡献。

$$
s(q,\mathrm{T01})\approx 0.981\,\frac{2.2}{2.264}
                         +0.470\,\frac{4.4}{3.264}
                         \approx 1.587.
$$

T03 只命中「酒店」，长度更长，$K(\mathrm{T03})\approx1.457$，得分 $0.470\times 2.2/2.457\approx0.421$。T02 未命中查询词，得 0。用 $b=0$ 再算一遍，看看 T01 与 T03 受到的变化是否相同。

## Python 实现

以下代码计算一个出现过的词项的贡献。项目里的打分器把这一步用于每条命中的 posting。

```python
from math import log1p
from examples.travel_search import load_catalog, rank_lexical

def bm25_term(tf, df, length, avg_length, n, k1=1.2, b=0.75):
    if tf == 0:
        return 0.0
    idf = log1p((n - df + 0.5) / (df + 0.5))
    norm = k1 * (1 - b + b * length / avg_length)
    return idf * tf * (k1 + 1) / (tf + norm)

score_t01 = bm25_term(1, 1, 5, 14 / 3, 3) + bm25_term(2, 2, 5, 14 / 3, 3)
catalog = load_catalog()
results = rank_lexical(catalog, ["西湖", "酒店"], k1=1.2, b=0.75)
assert abs(results[0][1] - score_t01) < 1e-9
print([(doc_id, round(score, 3)) for doc_id, score in results])
```

到 [BM25 实验](../labs.md#bm25) 分别调节 $b$ 和 $k_1$。记录 $k_1=0$ 时两个命中商品的「酒店」贡献。再把 $k_1$ 调回 1.2，比较 $b=0$ 与 $b=1$ 的结果。

## Bad Case

查询「带娃住哪里」和商品「苏州太湖亲子酒店」意图接近，词项交集可能是空。BM25 只能给出现过的词项加分。先用领域同义词和反例验证修复范围，再在后续课程对比向量召回。

另一个问题是热度。一个订单多的酒店可能获得更多展示机会，仅凭订单数难以区分相关性与曝光。保留查询、曝光位置、商品和订单时间，后续用可复现的归因窗口构造标签。BM25 可以进排序特征，仍需独立检查相关性。

## 随堂测试

??? question "1. 当 b 为 0，长文档还会在长度项上被惩罚吗？"
    不会。$K(d)$ 化简为 $k_1$。词频、IDF 等因素仍可造成打分差异。

??? question "2. 两条文档只在某个查询词的出现次数上不同。k1 为 0 时，该词贡献如何比较？"
    二者都出现该词时，分子分母中的词频约掉，贡献都等于 IDF。

## 面试问题

- BM25 如何减少重复词与长描述对排名的影响？为什么一组参数未必适合所有字段？
- 多路召回里，BM25 分数如何与余弦相似度共同使用？怎样保留各路候选的来源信息？

## 项目实践

用「西湖 酒店」「杭州 门票」「带娃住宿」保存 TF-IDF 与 BM25 的 Top 3 和逐词贡献。为每条查询人工写下期望商品，把报告标注为合成案例。将调参用的例子与验收例子分开，保留一个零词面重叠的查询供 Day 7 对比。

## 参考文献

- Stephen Robertson、Hugo Zaragoza（2009），*The Probabilistic Relevance Framework: BM25 and Beyond*。 [论文 DOI](https://doi.org/10.1561/1500000019)
- Apache Lucene 9.12.1 API，说明默认参数和 IDF 的具体形式。 [BM25Similarity](https://lucene.apache.org/core/9_12_1/core/org/apache/lucene/search/similarities/BM25Similarity.html)
