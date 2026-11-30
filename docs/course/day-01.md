---
lesson:
  day: 1
  status: ready
  minutes: 13
  summary: 把合成商品做成可查询的索引，手算 AND、OR 与最少匹配词数。
---

# Day 1 · 倒排索引

用户在旅行 App 里输入「西湖 酒店」。如果每次都读取所有商品并检查标题，查询就会和商品总量一起变慢。把每个词出现在哪些商品里提前记下来，查询时只需要读少量列表。

今天用三个合成商品实现候选召回。学完后，你能区分候选召回、相关性排序与结构化过滤，并解释一个商品为什么进入了候选集。

## 业务问题

搜索从用户明确给出的查询开始。推荐系统常用用户历史交互生成候选，搜索则先要对眼前的意图负责。搜索「西湖 酒店」时，召回层先找到匹配商品，排序层才会考虑湖景、位置或价格。候选里缺少合适商品时，后面的排序无法把它补回来。

合成商品的词项从标题和简短卖点抽取，保留重复出现的词。后续课程沿用同一份数据。

| 商品 | 标题 | 索引词项 |
| --- | --- | --- |
| T01 | 杭州西湖湖景酒店 | 杭州、西湖、酒店、湖景、酒店 |
| T02 | 杭州灵隐寺门票 | 杭州、灵隐寺、门票 |
| T03 | 苏州太湖亲子酒店 | 苏州、太湖、亲子、酒店、泳池、早餐 |

## 算法原理

正向记录从商品 ID 找到它的内容。倒排索引从词项 $t$ 找到文档 ID 列表 $P(t)$，列表中的一项叫 posting。每项可以附带词频或位置。文档频率 $\mathrm{df}(t)=|P(t)|$ 统计命中文档数。同一商品里出现两次「酒店」，其词频是 2，对文档频率的贡献仍是 1。

按商品 ID 排序的列表可以用两个指针求交集。相等时收下该 ID 并同时前移，较小的一侧单独前移。两份列表分别长 $m,n$ 时，扫描的时间复杂度是 $O(m+n)$。多个 AND 条件可优先合并较短的列表来缩小中间结果，本课代码则用 Python 集合表达同样的语义。

```mermaid
flowchart LR
    products["商品字段"] --> tokens["生成词项"]
    tokens --> postings["写入倒排列表"]
    query["用户查询"] --> lookup["查词并合并列表"]
    postings --> lookup
    lookup --> candidates["候选商品"]
```

## 手算示例

商品 T01 和 T03 含「酒店」，只有 T01 含「西湖」。于是 $P(\text{酒店})=\{\mathrm{T01},\mathrm{T03}\}$，$P(\text{西湖})=\{\mathrm{T01}\}$。

$$
\begin{aligned}
\mathrm{AND}(t_1,t_2)&=P(t_1)\cap P(t_2),\\
\mathrm{OR}(t_1,t_2)&=P(t_1)\cup P(t_2).
\end{aligned}
$$

| 操作 | 候选 | 解释 |
| --- | --- | --- |
| 西湖 AND 酒店 | T01 | 两个词项都出现 |
| 西湖 OR 酒店 | T01、T03 | 至少匹配一个词项 |
| 西湖 AND 游船 | 空 | 当前样本库里没有「游船」 |

再算「杭州 AND 门票」。从 $P(\text{杭州})$ 的 T01 和 $P(\text{门票})$ 的 T02 比较，先前移杭州指针到 T02，收下 T02 后结束。这样只访问相关列表。

试试切好词的「西湖 / 酒店 / 快速入住」。库里没有「快速入住」，三个词做 AND 会得到空集，做 OR 会把只匹配「酒店」的 T03 也召回。若改成至少命中两个不同词，T01 命中「西湖、酒店」而通过，T03 只命中一个词。这个阈值适合处理中间程度的文本匹配。用户明确要求的服务要另查商品字段，见 [Day 6](day-06.md)。

## Python 实现

从仓库根目录运行。索引值保存每个词项在各商品里的词频，供后面的打分使用。

```python
from collections import Counter, defaultdict
from examples.travel_search import boolean_search, load_catalog

postings = defaultdict(dict)
for product in load_catalog():
    for term, tf in Counter(product["tokens"]).items():
        postings[term][product["id"]] = tf

assert postings["酒店"] == {"T01": 2, "T03": 1}
assert boolean_search(postings, ["西湖", "酒店"]) == ["T01"]
assert boolean_search(postings, ["西湖", "酒店"], require_all=False) == ["T01", "T03"]

query_terms = ["西湖", "酒店", "快速入住"]
matched_terms = Counter(
    doc_id for term in set(query_terms) for doc_id in postings.get(term, {})
)
assert dict(matched_terms) == {"T01": 2, "T03": 1}
assert sorted(doc_id for doc_id, count in matched_terms.items() if count >= 2) == ["T01"]
```

索引构建的一次扫描要处理全部词项。对于可变化的商品目录，记下新旧词项的差异，更新受影响的列表。例如 T01 去掉湖景描述后，还要移除「湖景」下的旧 posting，否则查询仍会召回它。

## Bad Case

查询「西湖住宿」中的「住宿」与商品里的「酒店」词面不同。严格 AND 可能返回空集。改用 OR 后，「酒店」很泛，苏州商品也会进入候选。记录零结果查询、触发的词项及候选 ID，才能判断问题是在分词、同义词覆盖还是候选逻辑。用于召回扩展的同义词，也要用地点和品类反例验证。

词项相交只保证词都出现。如果业务要表达「西湖 酒店」两个词相邻且顺序一致，需要保留词的位置并做短语匹配。对于「西湖附近的酒店」，还要把「附近」交给地理位置判断。

## 随堂测试

??? question "1. 「酒店」出现三次，为什么 DF 等于 2？"
    DF 数的是商品。T01 出现两次，T03 出现一次，共两条 posting。三次是词项在整个集合中的总出现次数。

??? question "2. 新增一个从未出现过的查询词，AND 与 OR 各有什么变化？"
    AND 要与空列表求交，所以没有候选。OR 要与空列表求并，原来的候选保持原样。如果要求至少匹配两个词，数的是不同词项。T01 的「酒店」出现两次，仍只算命中一项。

## 面试问题

- 如何用有序列表做交集？列表长度差距很大时还能怎样跳过无关区间？
- 词频、文档频率与词项位置各解决什么问题？哪个字段会增加索引体积？

## 项目实践

把 T04「苏州博物馆门票」加入本地商品列表，给它添加「苏州、博物馆、门票」三个词项。保存更新前后的 posting 快照，并验证「苏州 AND 门票」从无结果变为 T04，而「杭州 AND 门票」仍是 T02。为不存在的词加一条断言。

## 参考文献

- Christopher D. Manning、Prabhakar Raghavan、Hinrich Schütze（2008），*Introduction to Information Retrieval* 第 1 章介绍倒排索引构建与布尔查询。 [Boolean Retrieval](https://www.cambridge.org/highereducation/books/introduction-to-information-retrieval/669D108D20F556C5C30957D63B5AB65C/boolean-retrieval/EC56744EC20E2D93329799945F365BBF)
