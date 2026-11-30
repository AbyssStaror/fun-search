---
lesson:
  day: 2
  status: ready
  minutes: 14
  summary: 实现词典最长匹配，比较多粒度切词与字段索引。
---

# Day 2 · 中文分词

用户输入「杭州西湖酒店」。索引词项是「杭州」「西湖」「酒店」，查询文本却没有空格。分词决定了系统用哪些键查倒排表。词界一旦出错，候选和后续打分都会变。

今天实现正向最长匹配，观察词典新增一个长词后，召回甚至可能下降。

## 业务问题

旅游查询混着景点、城市、酒店名、品牌词和数字。例如「杭州Ｗ１２酒店」包含全角字母和数字。索引和查询通常需要共享规范化规则。新增别名时先检查原始输入与规范化结果，再对照切词结果和实际命中的商品。

一个商品可分别索引标题、地点、卖点。共用词表能使查询可匹配，保留字段则能让排序判断同一个「西湖」是在标题、地点还是一段泛化描述里。

## 算法原理

先用 Unicode NFKC 统一常见宽度差异，再将拉丁字母转小写。比如「Ｗ１２」变成「w12」。示例直接移除分隔符。原文应留给展示、回溯，以及需要精确保留符号的商品编号。

从每个中文位置 $i$ 起，最长匹配在词典 $\mathcal V$ 允许的范围内取最长词。若前缀里没有词典词，退回到单字并继续。下面用 $\mathcal L_i$ 记录所有合法前缀词的长度，取最大值 $\ell_i$。

$$
\mathcal L_i=\{\ell\ge 1\mid x[i:i+\ell]\in\mathcal V,\ i+\ell\le |x|\},\qquad
\ell_i = \max(\mathcal L_i\cup\{1\}).
$$

词表最长词宽度为 $M$ 时，每个位置最多做 $M$ 次词典探测。实际开销还包括 Python 字符串切片。大词表可以用前缀树减少重复扫描。这里用小词表追踪每一步。

同一段「西湖酒店」可以切出不同粒度。单字切分得到「西 / 湖 / 酒 / 店」，二元字符 n-gram 滑过每对相邻字，得到「西湖 / 湖酒 / 酒店」。词典可以保留「西湖 / 酒店」这样的词界，序列标注还可以利用前后文学习词界。多粒度字段增加部分匹配机会，也会增加索引体积，并引入「湖酒」这样的跨词片段。

索引侧分析器负责生成可查的词项，查询侧分析器负责生成查找键。两侧通常共用规范化和主要词表，也可以在查询侧做同义词扩展。扩展出的词仍要在目标字段里拥有 posting。

## 手算示例

下表用「杭州、西湖、酒店」作为词表，逐步切分「杭州西湖酒店」。

| 起点 | 最长匹配 | 接下来从哪里读 |
| --- | --- | --- |
| 0 | 杭州 | 西 |
| 2 | 西湖 | 酒 |
| 4 | 酒店 | 字符串结尾 |

现在加入词项「西湖酒店」。从第 2 位开始，算法优先吃掉整个「西湖酒店」，输出「杭州 / 西湖酒店」。如果索引侧还没更新，T01 里的「西湖」「酒店」不能为新词项提供 posting。即使索引侧重建过，过长的词也可能减少与其他文档的共享匹配。

做字段设计时，可以给 T01 的标题做全文切词，将实体链接输出的 POI ID 存为精确值，再把品类「酒店」用于等值过滤。标题 posting 的词项位置可以验证「西湖 酒店」是否为相邻的短语，字符偏移则用于定位原句里的高亮范围。

## Python 实现

示例手工提供简短词表。项目里可从商品索引收集词项做初始词表，并单独维护新增的地点、品牌和同义词。

```python
from examples.travel_search import normalize, tokenize

words = {"杭州", "西湖", "酒店"}
assert normalize("Ｗ１２ 酒店") == "w12 酒店"
assert tokenize("杭州Ｗ１２酒店", words) == ["杭州", "w12", "酒店"]

before = tokenize("杭州西湖酒店", words)
after = tokenize("杭州西湖酒店", words | {"西湖酒店"})
print(before)  # ['杭州', '西湖', '酒店']
print(after)   # ['杭州', '西湖酒店']
```

在本课实现里，拉丁字母和数字组成的连续片段保留为一个词项，中文最长匹配限定在代码所覆盖的基本范围内。换用真实词表时，要为少见地名、混合脚本和带标点的品牌补充样例。

## Bad Case

「南京市长江大桥」既可以先匹配「南京市」也可能受词典中「市长」影响。前向最长匹配只看当前位置的长度，缺少句意判断。「西湖边上买杯咖啡」里的动词，与旅游类目之间也存在词典没有表达的关系。

词汇覆盖与粒度需要结合候选质量看。记录切词前后命中的相关商品，以及被多召回的不相关商品。为关键景区维护别名可以修复一些词面差异，过宽的别名则会把其他城市的同名景点引入候选。

## 随堂测试

??? question "1. 词表只含「杭州」和「酒店」时，「杭州湖景酒店」怎样分？"
    「杭州 / 湖 / 景 / 酒店」。从「湖」起没有词典匹配，所以逐字回退。

??? question "2. 为什么词表上线时要同时检查查询侧和索引侧？"
    查询词是查倒排表的键。两侧版本不一致时，规范化相同的文本也可能落到不同的键上。用同一批样例比对词项与候选可以发现差异。

## 面试问题

- 什么时候选择粒度更细的分词或字符 n-gram？召回率、误匹配和索引大小如何变化？
- 如何用离线重建和版本切换，让查询在索引更新期间用到配套的分词规则？

## 项目实践

写三条合成查询「杭州西湖酒店」「西湖Ｗ１２酒店」「太湖亲子住宿」。保存词项与 AND、OR 两套候选。分别扩充长词「西湖酒店」与同义词「住宿 → 酒店」，把每次变化对应到索引版本和查询词。至少记录一个召回变差的反例。

## 参考文献

- Unicode Consortium，Unicode Standard Annex #15。 [Unicode Normalization Forms](https://unicode.org/reports/tr15/)
- Thomas Emerson（2005），介绍中文分词评测以及不同数据集的分词标准。 [The Second International Chinese Word Segmentation Bakeoff](https://aclanthology.org/I05-3017/)
- Manning、Raghavan、Schütze（2008），*Introduction to Information Retrieval* 第 2 章介绍分词与词表。 [The Term Vocabulary and Postings Lists](https://www.cambridge.org/highereducation/books/introduction-to-information-retrieval/669D108D20F556C5C30957D63B5AB65C/the-term-vocabulary-and-postings-lists/ED26D3C6F7EBDC3E0FB53B160874AB72)
- Elasticsearch 文档说明如何生成字符 n-gram，以及如何给同一字段配置查询侧分析器。 [N-gram tokenizer](https://www.elastic.co/docs/reference/text-analysis/analysis-ngram-tokenizer) · [search_analyzer](https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/search-analyzer)
