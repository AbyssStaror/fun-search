---
lesson:
  day: 18
  status: ready
  minutes: 12
  summary: "先过滤不合格商品，再用 MMR 减少同款占位，比较相关性和多样性的取舍。"
---

# Day 18 · 搜索重排与多目标优化

## 业务问题

用户搜「上海迪士尼一日游，800 元以内」。精排给两份近乎相同的基础行程都打了高分。如果它们同时占据前三位，用户就少了一个比较其他玩法的机会。搜索重排（Re-ranking）在精排之后决定最终展示的**列表**。去重和保留不同玩法只依赖查询、商品与候选分数，当前 MVP 就能复算。

## 从硬约束到列表目标

先检查景点、预算、适用人群和可用日期等明确约束。MVP 在召回截断前尽量下推过滤，合并候选后再校验。下面从拿到候选的阶段开始演示。接着选择如何兼顾相关性、差异和业务效用。

### 多目标分数的口径

在订单必须先经点击、且归因口径一致的简化漏斗里，单次曝光的下单概率是

$$
p_{\mathrm{click,order}}=p_{\mathrm{click}}\,p_{\mathrm{order}\mid\mathrm{click}}.
$$

假设每次转化成交 399 元，点击率 20%、点击后转化率 10%，则曝光后的预期成交额是 $0.20\times0.10\times399=7.98$ 元。若已有曝光口径的转化概率，直接乘成交金额。弱归因可能允许无点击订单，须先确认标签口径。[Day 15.5 的归因规则](day-15-5.md)

加权融合可以把相关性和业务效用放到同一条规则里，例如 $s=a\,r+b\,u$，其中 $r$ 是相关性分，$u$ 是通过固定口径缩放后的效用。权重和尺度都影响结果。当前缺少真实曝光与订单，漏斗数字只用来核算定义。训练转化模型、调收益权重和验证线上成交额需要真实反馈。

### MMR 如何选择下一个商品

最大边际相关性（Maximal Marginal Relevance，MMR）先选相关性最高的商品，然后逐位选分数最高的剩余候选。设 $S$ 为已选集合，$r_i$ 为候选 $i$ 的查询相关性，$\mathrm{sim}(i,j)$ 为商品两两相似度。

$$
m_i=\lambda r_i-(1-\lambda)\max_{j\in S}\mathrm{sim}(i,j).
$$

$\lambda$ 越大越重视相关性。选入一个商品后，下一轮需要重新计算最大相似度。这个示例用合成行程分组定义相似度，同组取 0.95，异组取 0.25。实际使用时可以由标准 SKU、供应商与行程属性构造，完全相同的商品 ID 可先合并。

## 手算一页旅游搜索结果

以下商品、精排分数和评估标签都是合成的。分级标签 3 表示完全满足主要需求，2 表示相关但细节略有偏差，0 表示不符合。标签用于评估，算法只读取候选分数、约束字段与行程类型。

| 候选 | 行程类型 | 景点 | 价格 | 相关性分 | 标签 |
| --- | --- | --- | ---: | ---: | ---: |
| P1 | 基础团 A | 上海迪士尼 | 399 | 0.97 | 3 |
| P2 | 基础团 B | 上海迪士尼 | 419 | 0.94 | 3 |
| P3 | 亲子导览 | 上海迪士尼 | 599 | 0.88 | 2 |
| P4 | 夜间赏景 | 上海迪士尼 | 699 | 0.86 | 2 |
| X | 基础团 | 环球影城 | 389 | 0.99 | 0 |

先去掉 X，P1 第一个入选。取 $\lambda=0.7$，P2 和 P3 的第二位得分分别为 $0.7\times0.94-0.3\times0.95=0.373$ 和 $0.7\times0.88-0.3\times0.25=0.541$。P4 得 0.527，因此 P3 第二个入选。第三轮 P4 的相似度惩罚仍为 $0.3\times0.25$，排在 P2 前面。前三名的行程类型由两类变成三类，但少了一个标签为 3 的商品。

## Python 实现

使用标准库即可运行。两组共用同一批合格候选。分数按三位小数展示，选择时使用未舍入的值，同分按商品 ID 排序。

~~~python
from math import log2

rows = [
    ("P1", "基础团", "迪士尼", 399, 0.97, 3),
    ("P2", "基础团", "迪士尼", 419, 0.94, 3),
    ("P3", "亲子导览", "迪士尼", 599, 0.88, 2),
    ("P4", "夜间赏景", "迪士尼", 699, 0.86, 2),
    ("X", "基础团", "环球影城", 389, 0.99, 0),
]
eligible = [row for row in rows if row[2] == "迪士尼" and row[3] <= 800]
baseline = sorted(eligible, key=lambda row: (-row[4], row[0]))


def mmr(ordered, k, weight):
    remaining = ordered.copy()
    picked = []
    while remaining and len(picked) < k:
        # 第一位以精排分为准，之后扣除和已选行程的最大相似度。
        def score(row):
            if not picked:
                return row[4]
            similarity = max(0.95 if row[1] == item[1] else 0.25 for item in picked)
            return weight * row[4] - (1 - weight) * similarity

        best = min(remaining, key=lambda row: (-score(row), row[0]))
        remaining.remove(best)
        picked.append(best)
    return picked


def dcg(ranking):
    return sum((2 ** row[5] - 1) / log2(position + 2)
               for position, row in enumerate(ranking))


ideal = sorted(eligible, key=lambda row: -row[5])[:3]
reranked = mmr(baseline, k=3, weight=0.7)
assert [row[0] for row in mmr(baseline, k=3, weight=1)] == ["P1", "P2", "P3"]
assert [row[0] for row in reranked] == ["P1", "P3", "P4"]
for name, ranking in [("baseline", baseline[:3]), ("MMR", reranked)]:
    print(name, [row[0] for row in ranking],
          len({row[1] for row in ranking}), f"{dcg(ranking) / dcg(ideal):.3f}")
~~~

输出按顺序给出商品、行程类型数与 NDCG@3。原序为 `P1 P2 P3`、2 类、1.000，MMR 为 `P1 P3 P4`、3 类、0.805。用同一套人工标签核对取舍。[Day 14 的 NDCG 口径](day-14.md)

## Bad Case

- 「上海迪士尼成人普通票」意图明确。为增加多样性插入儿童票或套票可能破坏需求。先过滤明确限制，再减小多样性惩罚。
- 如果只有两件商品满足约束，允许 Top 3 返回两件。若提供其他景点或超预算商品作为备选，应明确标明哪些条件被放宽。

## 随堂测试

??? question "当 λ 取 1 时，P2 还是 P3 排第二？"
    P2。相似度惩罚变为 0，P2 的 0.94 大于 P3 的 0.88。X 在硬过滤时已排除。

??? question "两类变三类，为什么 NDCG@3 会下降？"
    标签为 2 的 P4 替换了标签为 3 的 P2，且 P3 提前占据第二位。NDCG 用同一个理想排序归一化，比较的是位置折扣后的相关性收益。

## 面试问题

- 为什么同一个候选在 MMR 的不同选位上会得到不同分数？
- 怎样检查预期成交额中的转化概率是否已包含点击概率？

## 项目实践

维持一条可回放的「硬过滤 → 按精排分排序」基线。用同一候选、同一 K 和同一组标注比较 MMR，分别记录硬约束违规数、NDCG@K、不同玩法数量和耗时。再加一条明确票种的查询验证策略收紧。当前三商品目录规模很小，可先把本页样例作为独立用例。[Travel Search MVP](../project.md)

## 参考文献

- Jaime Carbonell、Jade Goldstein，SIGIR 1998，介绍按相关性和新颖性重排的 MMR 方法。[原论文](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf)
- Xiao Ma 等，SIGIR 2018，说明点击后转化建模的样本选择和数据稀疏问题。[Entire Space Multi-Task Model](https://arxiv.org/abs/1804.07931)
