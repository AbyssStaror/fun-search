---
lesson:
  day: 13
  status: ready
  minutes: 15
  summary: "将 BM25、向量和业务候选融合成可追踪的商品列表，手算并实现 RRF。"
---

# Day 13 — 混合召回（Hybrid Retrieval）与 RRF

## 业务问题

我们已经学习了 BM25 的词项匹配、双塔和 ANN 的语义召回，以及基于景点、票种等字段的业务召回。混合召回（Hybrid Retrieval）把多路候选合并，为下游精排提供一个统一列表。今天要解决的是各路分数尺度不同、商品重复和硬约束如何处理的问题。

用户搜索「上海迪士尼亲子游，免排队的成人门票，预算 500 元以内」。下面是七个合成候选，用来观察不同通道各自擅长找回哪些商品。

| 商品 ID | 商品标题 |
| --- | --- |
| P1 | 上海迪士尼成人门票 |
| P2 | 上海迪士尼快速通行服务 |
| P3 | 上海迪士尼亲子套票 |
| P4 | 上海迪士尼尊享快速通行套餐 |
| P5 | 上海迪士尼成人优惠门票 |
| P6 | 上海迪士尼儿童门票 |
| P7 | 上海迪士尼早享卡 |

- **BM25 词法召回**擅长匹配景点名称、品牌、票种等精确词项。P1 命中了「上海迪士尼」和「成人门票」。P2、P4 也可能通过景点名进入列表，但标题中没有和「免排队」完全相同的词。
- **Dense Retrieval 语义召回**用双塔编码查询 $q$ 和商品 $p_i$，按 $q^\top p_i$ 等相似度打分。如果模型学到「免排队」与「快速通行」语义接近，P2 和 P4 可能排得更靠前。「成人票」和「儿童票」也可能相似，仍需核对票种。
- **业务召回**利用明确的 POI、票种、库存和商品类型。当用户已在景区页时，POI 可直接来自页面上下文。先用 `poi_id = 'shanghai_disney'` 和上架状态筛选，具备业务优先级时再输出有序商品列表。

~~~mermaid
flowchart TD
    Query[用户查询] --> Parse[解析景点、意图、票种与预算]
    Parse --> Lexical[BM25 词法候选]
    Parse --> Dense[双塔语义候选]
    Parse --> Business[有序业务候选]
    Lexical --> Fusion[按商品 ID 合并，用 RRF 排序]
    Dense --> Fusion
    Business --> Fusion
    Fusion --> Candidate[校验硬约束，截断并交给精排]
~~~

例如每路取 Top 100，合并去重后最多 300 件，再留 Top 200 给精排。这里的数字用于演示候选预算。在执行各路召回时也可以前置已明确的硬约束，减少无效候选占用窗口。

## 算法原理

### 为什么用排名融合？

假设 BM25 给 P1 打 18.6 分，向量通道给 P2 打 0.92 分。BM25 分数受词项统计和文档长度影响，余弦相似度在 $[-1,1]$，数值直接相加时可能被尺度较大的一路主导。Reciprocal Rank Fusion（RRF，倒数排名融合）使用商品在每条结果列表中的名次。

$$
\operatorname{RRF}(d)=
\sum_{i:\,d\in R_i}
\frac{1}{k+\operatorname{rank}_i(d)}.
$$

$R_i$ 是第 $i$ 路召回截断后的排序列表，$\operatorname{rank}_i(d)$ 从 1 开始。商品缺席某路时，该路得分为零。$k$ 是排名平滑常数。RRF 原论文取 $k=60$，Elasticsearch 8.19 的默认值也是 60。以下手算取 10。

| 名次 | $k=10$ 时的单路贡献 |
| ---: | ---: |
| 1 | $1/11\approx0.0909$ |
| 2 | $1/12\approx0.0833$ |
| 3 | $1/13\approx0.0769$ |
| 5 | $1/15\approx0.0667$ |
| 10 | $1/20=0.0500$ |
| 20 | $1/30\approx0.0333$ |

较小的 $k$ 强调头部。较大的 $k$ 会让靠后名次与第一名的贡献比例更接近，商品在多路出现的影响也更明显。候选窗口控制每路有多少商品能参与融合。窗口为 10 时，第 11 名对这一通道的贡献是零，即使它出现在别的列表中。

### 业务条件怎样接入？

如果 POI 商品通道有自己的优先级，例如 P1、P3、P5 的顺序来自可解释的业务排序规则，就可以把它作为一份列表参与 RRF。当业务条件只定义了候选资格，就用它筛选各路候选。预算、票种、上下架状态应按业务字段核对。「快速通行」语义相近时，还要了解它是包含门票的套餐还是一个附加服务。

RRF 的候选池是 $C_{\mathrm{BM25}}\cup C_{\mathrm{Dense}}\cup C_{\mathrm{Business}}$。如果目标商品完全不在这个并集里，应检查分词、向量召回窗口、商品索引覆盖和过滤规则。

### 与线性融合的取舍

Linear Fusion（线性分数融合）先处理各路分数尺度，再按权重汇总。例如以归一化分数计算 $0.4\widehat s_{\mathrm{BM25}}+0.4\widehat s_{\mathrm{Dense}}+0.2\widehat s_{\mathrm{Business}}$。

| 维度 | RRF | 线性融合 |
| --- | --- | --- |
| 输入 | 各路名次 | 归一化分数 |
| 基础配置 | 平滑常数、候选窗口 | 归一化方法、权重、缺席分数 |
| 保留的信息 | 排序顺序 | 归一化后的分数差 |
| 适合验证的场景 | 多路召回的初始基线 | 用标注数据调权重并表达业务偏好 |

Min–Max、Z-Score 或 L2 归一化都需要处理空列表、分数相同和缺席商品。比较混合策略时，应固定输入窗口、输出候选数和评估查询，再判断效果和成本。

## 手算示例

用前面的七件商品模拟三条排序列表。BM25 是 P1、P5、P4、P3、P2，Dense 是 P4、P2、P3、P7、P1，有序业务通道是 P1、P3、P5、P6。下表演示融合，稍后才根据结构化字段判定候选资格。取 $k=10$，分数按四位小数显示，排序时用完整值。

| 商品 | BM25 名次 | Dense 名次 | 业务名次 | 得分计算 | RRF |
| --- | ---: | ---: | ---: | --- | ---: |
| P1 | 1 | 5 | 1 | $1/11+1/15+1/11$ | 0.2485 |
| P3 | 4 | 3 | 2 | $1/14+1/13+1/12$ | 0.2317 |
| P4 | 3 | 1 | — | $1/13+1/11$ | 0.1678 |
| P5 | 2 | — | 3 | $1/12+1/13$ | 0.1603 |
| P2 | 5 | 2 | — | $1/15+1/12$ | 0.1500 |
| P6 | — | — | 4 | $1/14$ | 0.0714 |
| P7 | — | 4 | — | $1/14$ | 0.0714 |

P3 在三路分别排第四、第三、第二，累加后排第二。P4 在语义通道排第一，合并后排第三。P6 与 P7 同分，示例按商品 ID 升序打破并列。若 P6 的业务字段表明它只适用于儿童，成人票过滤必须将它移除。

## Python 实现

对同一路候选按商品 ID 去重，保留第一次出现的顺序，再截取窗口。不同通道命中同一商品时累加贡献，并保留每路名次，供问题排查和下游特征使用。

~~~python
def rrf_fusion(result_lists, k=60, window=100):
    if k < 1 or window < 1:
        raise ValueError("k and window must be positive")

    scores = {}
    source_ranks = {}
    for source, results in result_lists.items():
        candidates = list(dict.fromkeys(results))[:window]
        for rank, product_id in enumerate(candidates, start=1):
            scores[product_id] = scores.get(product_id, 0.0) + 1 / (k + rank)
            source_ranks.setdefault(product_id, {})[source] = rank

    ordered = sorted(scores, key=lambda product_id: (-scores[product_id], product_id))
    return [(product_id, scores[product_id], source_ranks[product_id]) for product_id in ordered]


result_lists = {
    "bm25": ["P1", "P5", "P4", "P3", "P2"],
    "dense": ["P4", "P2", "P3", "P7", "P1"],
    "business": ["P1", "P3", "P5", "P6"],
}
fused = rrf_fusion(result_lists, k=10)
assert [product_id for product_id, _, _ in fused] == [
    "P1", "P3", "P4", "P5", "P2", "P6", "P7"
]
assert [round(score, 4) for _, score, _ in fused] == [
    0.2485, 0.2317, 0.1678, 0.1603, 0.1500, 0.0714, 0.0714
]
assert fused[0][2] == {"bm25": 1, "dense": 5, "business": 1}

duplicates = {"bm25": ["P1", "P1", "P5"], "dense": ["P4"]}
assert rrf_fusion(duplicates, k=10)[-1][2] == {"bm25": 2}
assert [row[0] for row in rrf_fusion(duplicates, window=1)] == ["P1", "P4"]

for product_id, score, ranks in fused:
    print(f"{product_id} {score:.4f} {ranks}")
~~~

### Elasticsearch 中的两路检索

沿用 [Day 12 的 Elasticsearch 示例索引](day-12.md#elasticsearch-knn)，并在支持 RRF retriever 的环境中运行。`standard` 进行文本匹配，`knn` 查找向量近邻。`rank_window_size` 设置融合前每路的结果窗口，`size` 控制最终返回量。

~~~text
POST fun-search-hnsw-demo/_search
{
  "size": 100,
  "retriever": {
    "rrf": {
      "retrievers": [
        {
          "standard": {
            "query": {"match": {"title": "上海迪士尼成人票"}}
          }
        },
        {
          "knn": {
            "field": "embedding",
            "query_vector": [0.12, 0.25, 0.31],
            "k": 100,
            "num_candidates": 300
          }
        }
      ],
      "rank_constant": 60,
      "rank_window_size": 100
    }
  }
}
~~~

如果只写入了例子里的 P1，预期返回 P1。上面的手算包含三路排序，Elasticsearch 这条请求演示词法和向量两路。实际使用时根据业务字段配置过滤，包括向量通道的预过滤。

## Bad Case

- **儿童票在多路命中后出现在成人票结果。** 先确认查询解析是否提取到票种和预算，再将明确的硬约束用于候选过滤。后置过滤时可扩大输入窗口，减少过滤后候选不足。
- **同一路重复写入同一商品。** 重复命中会让该通道多次贡献分数，还会挤占后续候选的窗口。先按业务商品 ID 去重，再计算名次。
- **语义通道上的长尾商品完全消失。** 分别查看各路覆盖与窗口。目标若在 Dense 的第 11 名，单纯调整融合常数无法让它从一个 Top 10 的 Dense 窗口进入候选。

## 随堂测试

??? question "1. 搜索「上海迪士尼成人门票」和「带孩子去上海迪士尼，最好不用排队」该用相同召回配置吗？"
    前者包含明确实体和票种，可以给词法通道更多候选预算。后者含自然表达和语义偏好，可以扩大语义通道窗口。两类查询都适合先保留统一配置作基线，再分组评估召回、延迟和硬约束满足率，决定是否按查询调整。

??? question "2. 为什么 P3 没在任何一路排第一，融合后还能高于 P4？"
    P3 的三项贡献之和是 $1/14+1/13+1/12\approx0.2317$。P4 从两路得到 $1/13+1/11\approx0.1678$。三路的累加让 P3 排得更靠前。

## 面试问题

- 某商品在词法路排第 8，在向量路排第 11，而融合窗口是 10。两路分别如何贡献？窗口和 $k$ 分别改变什么？
- 怎么区分某类查询的失败来自通道覆盖、融合排序还是硬约束过滤？需要保留哪些候选日志？

## 项目实践

在 [Travel Search MVP](../project.md) 接入三份候选名单。合并后保留 `bm25_rank`、`dense_rank`、`business_rank`、`rrf_score` 与按固定通道顺序编码的 `source_bitmap`，供精排和回放使用。比如 P1 三路都出现，来源位图是 `111`。

景区详情页已知 POI，可以先用 POI 候选与 LR 排序作为基线。通用搜索要先识别查询实体和票种，再拉取词法、语义和业务候选。在同一组合成查询上比较单路和融合结果，保持下游候选预算一致，再用下一课的方法评价覆盖率和约束满足率。保留足量、口径一致的曝光与订单标签后，可以将通道名次作为 LR、DeepFM 或其他排序模型的 Query–Item 特征。

## 参考文献

- Gordon V. Cormack、Charles L. A. Clarke、Stefan Büttcher，SIGIR 2009。[Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)。
- Elastic 官方文档。[Reciprocal rank fusion（8.19）](https://www.elastic.co/guide/en/elasticsearch/reference/8.19/rrf.html) · [Hybrid search](https://www.elastic.co/docs/solutions/search/hybrid-search)。
- OpenSearch 官方文档。[Score ranker processor](https://docs.opensearch.org/latest/search-plugins/search-pipelines/score-ranker-processor/)。
