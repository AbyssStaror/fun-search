---
lesson:
  day: 3
  status: ready
  minutes: 14
  summary: 从词频和文档频率推导得分，手算同一批商品如何随查询重新排序。
---

# Day 3 · TF-IDF

输入「西湖 酒店」，T01 命中两个词，T03 只命中「酒店」。我们希望「西湖」提供更强的区分信号。TF-IDF 用库内统计描述这种差异，同时保留商品对某词的重复强调。

今天实现一个可解释的稀疏打分器。每个总分都能分解到查询词项，并复算到小数点后三位。

## 业务问题

布尔召回告诉我们哪些商品命中词项。给出有序列表时，还需要相关性信号。搜索「湖景酒店」时，「酒店」是类目线索，「湖景」可以帮助区分同类商品。后续的排序模型可以把词项得分当成一个输入特征，再加入价格、时间、供给状态等信号。

## 算法原理

设 $N$ 是库里商品数，$\mathrm{df}(t)$ 为含有词项 $t$ 的商品数，$\mathrm{tf}(t,d)$ 为该词在商品 $d$ 中的次数。本课对 TF 直接用计数，对 IDF 采用加一平滑和自然对数。

$$
\mathrm{idf}(t)=1+\ln\frac{N+1}{\mathrm{df}(t)+1},\qquad
w(t,d)=\mathrm{tf}(t,d)\,\mathrm{idf}(t).
$$

总分是去重后的查询词集合 $U(q)$ 对应的各项权重之和。

$$
s(q,d)=\sum_{t\in U(q)} w(t,d).
$$

这等价于查询的二值词项向量与商品 TF-IDF 向量做点积。在语料里越常见的词，IDF 越接近 1。平滑让公式在 DF 为 0 时也有限，但词项没有 posting 时，所有商品的 TF 都是 0。常见变体会对 TF 取对数、对向量做 L2 归一化，或给查询词单独加权。比较实现前先对齐具体定义。

## 手算示例

在三条商品里，$\mathrm{df}(\text{西湖})=1$、$\mathrm{df}(\text{酒店})=2$。于是「西湖」的 IDF 为 $1+\ln 2\approx1.693$，「酒店」为 $1+\ln(4/3)\approx1.288$。

| 商品 | 西湖 TF | 酒店 TF | 总分 |
| --- | ---: | ---: | ---: |
| T01 | 1 | 2 | $1.693+2\times1.288\approx4.269$ |
| T03 | 0 | 1 | $1.288$ |
| T02 | 0 | 0 | $0$ |

中间步骤显示三位小数，合计使用未舍入的值。如果查询改成「酒店 酒店」，本课的查询去重规则使两次输入与一次输入同分。商品里的重复词项仍会改变 TF。

### 加一个词，第一名会变吗

只搜「酒店」时，T01 和 T03 的分数分别约为 2.575 和 1.288。接着搜「泳池 酒店」。「泳池」只在 T03 出现一次，IDF 约为 1.693，T03 的总分升到 2.981。T01 没命中「泳池」，保持 2.575，因此两件商品交换名次。手算时先标出每件商品命中的查询词，再分别乘 TF 和 IDF。

## Python 实现

只沿查询词的倒排列表累加分数。排序用商品 ID 固定平分时的顺序，让同一个查询在测试中可重复。

```python
from collections import Counter
from math import log
from examples.travel_search import build_index, load_catalog, rank_lexical

catalog = load_catalog()
postings = build_index(catalog)
score_by_id = Counter()

for term in dict.fromkeys(["西湖", "酒店"]):
    hits = postings.get(term, {})
    idf = 1 + log((len(catalog) + 1) / (len(hits) + 1))
    for doc_id, tf in hits.items():
        score_by_id[doc_id] += tf * idf

print(score_by_id.most_common())  # T01 ≈ 4.269，T03 ≈ 1.288

assert rank_lexical(catalog, ["酒店"], "tfidf")[0][0] == "T01"
pool_ranking = rank_lexical(catalog, ["泳池", "酒店"], "tfidf")
assert [(doc_id, round(score, 3)) for doc_id, score in pool_ranking] == [
    ("T03", 2.981),
    ("T01", 2.575),
]
```

试着在 [TF-IDF 实验](../labs.md#tf-idf) 输入「西湖 酒店」或「泳池」。观察 DF 和逐词贡献，再输入一个库外词看零匹配。实验表保留零分商品便于对照，MVP 的词项召回只输出命中的候选。

## Bad Case

查询「酒店」时，T01 的文档 TF 是 2，分数正好是 T03 的两倍。如果给 T01 的商品描述再重复十次「酒店」，本课公式仍线性加分。重复关键词可能来自字段拼接，也可能来自低质量描述。定位问题时，先拆解标题与卖点的贡献，再试文档长度归一化或词频饱和。

另一个误差来自语料边界。用全国商品估算的 IDF 和只用某城市商品估算的 IDF 可能不同。做特征工程时记录语料范围与统计版本，方便训练与服务端重现同一分数。

## 随堂测试

??? question "1. 若所有合成商品都含「杭州」，它的 IDF 是多少？"
    $\mathrm{df}=N$，分式为 1，自然对数为 0，IDF 等于 1。

??? question "2. 商品同时增加一项与查询无关的词，当前打分变化吗？"
    只要查询词的 TF、DF 和商品总数都相同，当前分数保持原值。本课公式没有长度归一化。下一课会引入文档长度。

## 面试问题

- 基于 TF-IDF 的点积与 TF-IDF 向量的余弦相似度有什么区别？
- 当热门商品的标题很短、长尾商品的描述很长，怎样判断词项分数对曝光的影响？

## 项目实践

在 MVP 输出里为每条候选记录查询、商品 ID、逐词贡献和总分。准备一条短文档与一条重复堆词的合成文档，验证 TF-IDF 可能放大重复。用这对样本作为 [Day 4](day-04.md) 的输入，比较排序、长度与各词贡献。

## 参考文献

- Manning、Raghavan、Schütze（2008），*Introduction to Information Retrieval* 第 6 章讨论 TF-IDF 和向量空间模型。 [Scoring, Term Weighting and the Vector Space Model](https://www.cambridge.org/highereducation/books/introduction-to-information-retrieval/669D108D20F556C5C30957D63B5AB65C/scoring-term-weighting-and-the-vector-space-model/A070D07ACCDBF9934E8B5A4CE38E6258)
- scikit-learn 文档包含加一平滑的 IDF，以及其工具默认使用的归一化设置。 [TF-IDF term weighting](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting)
