---
lesson:
  day: 16
  status: ready
  minutes: 15
  summary: "从一次查询构造 POI、品类与 BM25 特征，再用订单和归因曝光计算商品销量与查询转化率。"
---

# Day 16 — Query-Item 特征工程（Feature Engineering）

排序与评估 · 搜索特征体系、交叉特征、长尾统计与训练宽表

[Day 15.5](day-15-5.md) 从曝光和订单归因构造监督标签。假设同一个用户先搜「上海迪士尼门票」，再搜「上海迪士尼快速通行」。商品和价格都没变，普通门票和快速通行服务的优先顺序却可能对调。这节课从一次请求出发，算出每个候选与当前需求的匹配特征，再看召回分数和历史表现如何参与精排。商品、查询、行为日志与数值均为合成数据。

---

## 一、搜索精排的完整特征体系

先回顾我们目前已经学完的搜索链路。

~~~mermaid
flowchart TD
    Query["用户查询"] --> Understand["解析实体、意图与约束"]
    Understand --> Retrieval["BM25、向量和业务召回"]
    Retrieval --> Fusion["RRF 融合并截断候选"]
    Fusion --> Filter["复核硬约束"]
    Filter --> Features["为每个候选计算匹配特征"]
    Features --> Rank["LambdaMART 或深度排序"]
    Rank --> Results["输出排序分数"]
~~~

查询理解给召回提供实体和约束。支持带条件检索的通道可以先按硬约束筛选再取 Top K。多路合并去重后再复核一次，精排为剩余候选逐个打分。

搜索精排可以统一表示为：

$$
Score=f_\theta(Q,I,U,C)
$$

| 符号 | 含义 | 示例 |
|--------|--------|--------|
| Q | Query | 搜索词、搜索意图 |
| I | Item | 商品价格、销量 |
| U | User | 用户画像、历史行为 |
| C | Context | 时间、设备、地理位置 |

在已知景点的详情页上，推荐排序也可以使用景点、用户、商品和上下文。

$$
Score_{rec}=f_\theta(U,POI,I,C)
$$

景区详情页已经给出了 POI。在通用搜索入口，用户可能明确指定景点、把它当作地理锚点，或完全没提到景点。下一节用这三种情况说明实体特征的作用。

---

## 二、从在线 Query 到候选匹配

假设用户搜索：

> 上海迪士尼门票，500元以内

### 2.1 Query 特征在什么时候产生？

| 请求侧特征 | 例子 | 获取方式 |
| --- | --- | --- |
| `query_length` | 14 个字符，计入逗号 | 直接统计本次输入 |
| `token_count` | 标题检索部分切成「上海迪士尼」「门票」两个词 | 使用分词器，明确统计原文还是检索词 |
| `intent_type`、`budget` | 买门票、最高 500 元 | 查询理解（Query Understanding，QU）识别意图和价格约束 |
| `target_poi` | 上海迪士尼的标准 POI ID | 实体识别与链接。详情页内搜也可从页面上下文获取锚点 |

先在请求级拿到这些值，再与各个商品配对。热门查询的解析可以缓存，缓存要对应解析版本和实际用到的上下文。离线训练可读取历史请求保存的解析结果，或者使用当时可用的词典、模型和上下文回放。

### 2.2 同一个 Query 为什么还要算交叉特征？

假设请求 `R10` 找到三个候选。每个候选对应一行，三行共享同一个请求 ID 和同一份 Query 特征。

| 请求 ID | 商品 | 商品 POI | 品类 | 价格 | `poi_match` | `category_match` | `budget_gap` |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| R10 | D1 成人普通票 | 上海迪士尼 | 门票 | ¥399 | 1 | 1 | ¥101 |
| R10 | D2 成人快速通行 | 上海迪士尼 | 快速通行服务 | ¥299 | 1 | 0 | ¥201 |
| R10 | U1 成人门票 | 环球影城 | 门票 | ¥350 | 0 | 1 | ¥150 |

`poi_match` 比较查询目标与商品归属的标准 POI ID，`category_match` 比较意图与商品品类的业务映射。这里把普通门票、快速通行服务定义为两个品类。`price` 描述商品本身。有明确预算时，`budget_gap` 取预算减价格，D1 的差额是 $500-399=101$ 元。若没有预算，保留价格，将预算匹配标记为缺失。

看一个只拼接基础特征的 LR（逻辑回归）精排基线。一次请求内，Query 向量 $x_Q$ 固定，候选各有自己的商品向量 $x_i$。两个候选的 logit 相减后，Query 项抵消。

$$
\begin{aligned}
z_i &= w_Q^\top x_Q + w_I^\top x_i,\\
z_i-z_j &= w_I^\top(x_i-x_j).
\end{aligned}
$$

Sigmoid 单调递增，因此单独的 `query_length` 或 `target_poi` 可以改变请求间的预测概率，在这个加法模型里却无法改变同一请求的候选顺序。加上 $w_{QI}^\top\phi(Q,i)$ 后，`category_match` 会随意图和商品变化，同一对商品就能在两条 Query 下得到不同顺序。GBDT（梯度提升决策树）可以通过连续分裂学习部分交互。DeepFM 把因子分解机的二阶交互与深度网络结合，用于预测点击等目标。已经算出的距离、预算差等信号也可以直接输入这两类模型。

同样的思路还适用于用户与商品的交叉，例如用户历史客单价与当前价格的差。随着曝光数据积累，也可以按归一化 Query 和商品聚合历史点击，见本课的长尾统计部分。

### 2.3 POI 是召回过滤条件，还是精排特征？ { #poi-filter }

| 查询 | POI 承担的含义 | 如何处理 |
| --- | --- | --- |
| 上海迪士尼门票 | 已确认的景点归属 | 按商品 POI 过滤。R10 中 U1 出局，D1 和 D2 入精排。通过的商品 `poi_match` 都是 1 |
| 迪士尼附近的酒店 | 地理距离的锚点 | 看酒店坐标到景点的距离。酒店有自己的 POI ID，若指定「2 公里内」则按距离过滤 |
| 迪士尼门票，城市不明 | 存在多个可能的实体 | 保留候选实体或请求澄清。对不确定的关系保留 `unknown`，与已确认不匹配区分开 |

只有在约束明确且商品字段可靠时，才做精确过滤。召回服务支持结构化条件时，把过滤下推到 Top K 之前，避免不合格的商品抢占名额。以 Elasticsearch 为例，`bool.filter` 可以对 POI ID 或价格施加条件，过滤子句本身不参与打分。合并向量和业务召回之后仍需复核同一约束。[Elasticsearch 布尔查询](https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-bool-query)

本例把 POI 和明确预算当作硬条件，品类用于排序。若商品必须含入园资格，再加一项入园资格过滤。硬过滤前的三行是候选记录。如果实际只曝光了 D1，D2 与 U1 都没有可观测的点击标签。

### 2.4 手算标题 BM25，再比较其他文本信号 { #title-bm25 }

`bm25_title` 就是把本次检索词和候选的标题字段配对，得到一个 [Day 4 的 BM25 分数](day-04.md)。$t$ 是去重后的查询词，$D$ 是分词后的标题，$\mathrm{tf}(t,D)$ 是词在标题中的次数。$N$、$\mathrm{df}(t)$、$\mathrm{avgdl}$ 分别是标题语料的文档数、包含该词的文档数和平均标题长度。用 $K_D$ 记分母中随标题长度变化的一项。

$$
\begin{gathered}
\mathrm{BM25}(Q,D) = \sum_{t\in Q\cap D} \mathrm{IDF}(t)\,s(t,D),\\
s(t,D) =
\frac{\mathrm{tf}(t,D)(k_1+1)}{\mathrm{tf}(t,D)+K_D},\\
K_D = k_1\bigl(1-b+b|D|/\mathrm{avgdl}\bigr),\\
\mathrm{IDF}(t) = \log\!\left(1+\frac{N-\mathrm{df}(t)+0.5}{\mathrm{df}(t)+0.5}\right).
\end{gathered}
$$

用下面三个标题作为一个固定的玩具索引，空格标识词边界。查询词取「上海迪士尼」「门票」，预算单独处理。$N=3$，两个词各出现在 2 个标题中，$\mathrm{avgdl}=3$。用 $k_1=1.2,\ b=0.75$。所有命中词的词频是 1，标题与平均长度相同，所以 $s(t,D)=1$。每命中一个词贡献 $\log(1.6)\approx0.4700$，D1 命中两个词得到 0.9400。

| 商品 | 标题词序列 | 关键词覆盖率 | 标题 BM25 |
| --- | --- | ---: | ---: |
| D1 | 上海迪士尼 成人 门票 | 2/2 | 0.9400 |
| D2 | 上海迪士尼 快速通行 成人 | 1/2 | 0.4700 |
| U1 | 环球影城 成人 门票 | 1/2 | 0.4700 |

D2 和 U1 得分相同，但命中的词不同，POI 与品类信号可以把它们区分开。标题统计来自同一索引，硬过滤去掉 U1 后也沿用原索引的统计。若另外计算 `bm25_description`，商品描述使用自己的字段统计。在 Elasticsearch 中，`match` 会分析查询文本。复用 `_score` 前要核对查询字段、分析器、相似度和加权配置，因为多个计分子句可汇总到同一个 `_score`。[Elasticsearch 全文匹配](https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-match-query)

| 文本特征 | 能区分什么 |
| --- | --- |
| `query_coverage` | 统计命中的去重关键词占比。D1 是 $2/2$，关键词之间可以隔着其他词 |
| `phrase_match` | 「上海迪士尼 门票 成人」包含连续短语「上海迪士尼 门票」，D1 的原始词序列则没有 |
| `exact_match` | 规范化后的整个文本字段等于检索文本。候选标题多出「成人」时，短语可以命中，整字段匹配为 0 |
| `dense_similarity` | 比较 Query 与商品文本的向量。例如判断「快速通行」和「免排队服务」的语义接近程度。具体景区、日期和资格仍由结构化数据确认 |

### 2.5 用 Python 复算三行候选

在仓库根目录运行。示例复用 Day 4 的打分函数，先算标题分数，再验证通过 POI 和预算检查的候选。输出依次为请求、商品、POI 匹配、品类匹配、标题 BM25、预算差额。第一行是 `R10 D1 1 1 0.9400 101`，最后会列出进入精排的 D1 和 D2。

~~~python
from examples.travel_search import rank_lexical

request_id, target_poi, intent_category, budget = "R10", "disney", "门票", 500
terms = ["上海迪士尼", "门票"]
candidates = [
    ("D1", "disney", "门票", 399, "上海迪士尼 成人 门票"),
    ("D2", "disney", "快速通行服务", 299, "上海迪士尼 快速通行 成人"),
    ("U1", "universal", "门票", 350, "环球影城 成人 门票"),
]
title_index = [{"id": row[0], "tokens": row[4].split()} for row in candidates]
scores = dict(rank_lexical(title_index, terms))
eligible = []
for product_id, poi, category, price, _ in candidates:
    poi_match = int(poi == target_poi)
    category_match = int(category == intent_category)
    budget_gap = budget - price
    bm25_title = scores.get(product_id, 0.0)
    print(request_id, product_id, poi_match, category_match, f"{bm25_title:.4f}", budget_gap)
    if poi_match and budget_gap >= 0:
        eligible.append(product_id)

assert len(candidates) == 3 and eligible == ["D1", "D2"]
assert [round(scores[key], 4) for key in ("D1", "D2", "U1")] == [0.9400, 0.4700, 0.4700]
print("进入精排", eligible)
~~~

---

## 三、召回分数如何进入精排？

[BM25](day-04.md) 和向量余弦相似度都依赖具体的 Query 与 Item，本身就是交叉特征。「来自召回」描述分数在哪一步产出。`poi_match` 和 `category_match` 直接说明匹配了哪项业务要求，[RRF](day-13.md) 则汇总多个通道的名次。这些信号是否互补，要在同一批候选上验证。

假设混合召回得到以下五个商品。切换通道查看它对同一批候选的评分。

<div class="fs-lab" role="region" aria-label="分通道查看召回分数" data-feature-scores>
  <div class="fs-lab-table">
    <table class="fs-feature-table" aria-label="同一批商品的召回分数与价格">
      <thead>
        <tr><th scope="col">商品</th><th scope="col">BM25</th><th scope="col">Dense</th><th scope="col">RRF</th><th scope="col">价格</th></tr>
      </thead>
      <tbody>
        <tr><th scope="row">P1 成人普通票</th><td>18.6</td><td>0.72</td><td>0.032</td><td>¥399</td></tr>
        <tr><th scope="row">P2 成人快速通行票</th><td>15.2</td><td>0.96</td><td>0.031</td><td>¥459</td></tr>
        <tr><th scope="row">P3 儿童快速通行票</th><td>12.1</td><td>0.91</td><td>0.029</td><td>¥299</td></tr>
        <tr><th scope="row">P4 成人尊享套餐</th><td>13.5</td><td>0.94</td><td>0.028</td><td>¥699</td></tr>
        <tr><th scope="row">P5 成人优惠票</th><td>16.8</td><td>0.68</td><td>0.027</td><td>¥359</td></tr>
      </tbody>
    </table>
  </div>
  <div data-recall-channel-controls hidden>
    <label class="fs-feature-channel">
      召回通道
      <select>
        <option value="1">BM25</option>
        <option value="2">Dense</option>
        <option value="3">RRF</option>
      </select>
    </label>
    <ul class="fs-feature-bars" role="list" aria-label="当前通道商品得分"></ul>
  </div>
</div>

条形长度相对于当前通道的最高分缩放。表中的分值保留各自的量纲。

如果用户搜的是成人快速通行票，P1 的 BM25 和 RRF 最高，但 P2 的通行服务更符合意图。对精排而言，可以把 `fast_pass_match` 和 `ticket_type_match` 与词法和向量分数并列输入。特别受欢迎的商品若违反票种、预算等硬条件，仍在过滤阶段排除。

BM25、余弦相似度和 RRF 的量纲各不相同。表里的 18.6、0.72 和 0.032 不能当作同一尺度的概率相加。同一路的得分分布也会随 Query 变化。可保留分路原分，并对比分位或路内名次等表达。若使用相对分数，训练与线上必须用同一候选范围和 Top K 口径。

### 一个容易忽略的工程细节

上面的表是同一批候选都有分数的演示。在实际多路召回中，某个商品可能通过向量通道进入候选，BM25 分数虽为正，却排在该路 Top 100 之后。

| 情况 | 含义 |
|--------|--------|
| `bm25_title = 0` | 标题分数算过，结果为 0 |
| `bm25_title = NULL` | 没有算出或拿到标题分数 |
| `from_bm25 = 0` | 未被 BM25 通道召回，仍可以另行计算标题分数 |

标题 BM25 是基础相关性特征，可以对融合后的少量候选统一计算。复用召回分数时，明确记录通道、分数口径、缺失与路内排名。如果上游模型也用同一套点击或相关性标签训练，下游训练用当时可用的模型快照，或按时间滚动生成折外分数。避免用见过本条标签或未来数据的模型给该行打分。

---

## 四、Query-Item 的历史特征从哪里来？ { #feature-sources }

### 4.1 一笔订单能回答哪些问题？

回到 R10。用户在 12 月 16 日搜「上海迪士尼门票，500 元以内」，买了 D1。按 [Day 15.5 的同日规则](day-15-5.md#sample-sql)，这次曝光的购买标签是 1。等到归因完成、数据发布，这条记录就能为**以后的请求**提供历史信息。

| 想回答的问题 | 从哪里取数 | 一行代表什么 |
|---|---|---|
| D1 在各入口合计卖了多少？ | 有效订单明细 | 一条已去重的交易明细 |
| 搜这个词时，多少次 D1 曝光被点击？ | 搜索曝光与点击日志 | 一次实际曝光，附点击标记 |
| 这些曝光中有多少次关联了购买？ | 已归因搜索流量表 | 一次实际曝光，附成熟的购买标签 |
| 用户之前偏好哪类票？ | 订单明细、商品维表 | 给每笔购买补上当时的票种 |
| 购买者属于哪个年龄段？ | 交易记录、用户画像 | 给交易匹配当时可用的画像 |

**为什么不能只查订单表？** 假设过去 30 天 D1 在各入口共卖出 1,000 单。在一个归一化查询下，D1 有 2,000 次曝光，其中 100 次关联了购买。该查询下的曝光转化率是 $100/2000=5\%$。若把全站订单放到分子，会算出 $1000/2000=50\%$，连其他入口的购买也算给了这条 Query。

原始订单能补充搜索日志看不到的交易，流量表保留了大量**看过但没有买**的机会。做比率时，先圈定分母中的曝光，再数其中的正样本。

### 4.2 从景点货架迁移到搜索

第 2 节的 `category_match` 只看这次需求和商品属性。要回答“过去有相同需求的人看到它后买了吗”，还要决定哪些历史曝光算作**相同需求**。

| 货架案例中的特征组 | 聚合键与取数方式 | 放到搜索里怎么用 |
|---|---|---|
| TP · 商品 | 订单按商品类型、商品 ID 汇总 | D1 全站销量，换查询仍相同 |
| TPA / TPG · 人群 | 订单关联画像，按商品 × 年龄段或性别统计 | 反映分人群的购买规模，缺少曝光分母时不能推断转化率 |
| UT · 个人偏好 | 用户 × 票种。订单算购买量、成交额，流量算曝光、点击 | 同一个人买过其他景点成人票，也能给 D1 提供历史偏好 |
| PTP · 场景 | 已归因的详情页曝光按景点 × 商品汇总 | 搜索用实体 × 商品汇总搜索曝光，再用查询 × 商品区分意图 |
| PTPL · 场景与人群 | PTP 再按用户相对该景点的本地、异地拆分 | 搜索明确目的地时，可以比较本地与异地用户对年卡的转化表现 |

场景和粒度要分开选。详情页与搜索页即便指向同一 POI，也可能有不同的用户意图。没有搜索词的详情页记录不能直接生成 Query × Item 统计。**搜索词来自曝光时的请求**，需要将请求 ID 和归一化结果保留到归因样本里。

### 4.3 换个搜索词，哪些列跟着变？ { #query-history }

假设 R10 的预算条件单独解析。比较「上海迪士尼门票」与「上海迪士尼快速通行」两条归一化查询。取打分前已发布的 30 日统计，两行搜索数据按“转化曝光数 / 曝光数”展示。

| 统计范围 | D1 普通票 | D2 快速通行 |
|---|---:|---:|
| 全站订单 | 1,000 单 | 600 单 |
| 搜门票 | 100 / 2,000 | 10 / 500 |
| 门票转化率 | **5%** | 2% |
| 搜快速通行 | 10 / 1,000 | 40 / 400 |
| 快通转化率 | 1% | **10%** |

全站订单衡量成交规模，查询内转化率衡量每次曝光的转化效率。只按全站订单排序，两次都是 D1 领先。限定搜索词后，第二次 D2 的曝光更少，转化曝光却更多。若只保留“上海迪士尼”这个实体，两个需求又会混到一起。历史结果还受旧排序位置和人群选择影响，不能直接当成换位后的收益。

??? question "D1 在一个查询下有 100 次转化曝光，为什么不能说这个查询卖了 100 单？"

    若同日多次曝光都关联到一笔订单，正样本行数会大于独立订单数。转化率的单位是曝光，销量的单位是订单。统计成交额还要先解决同一笔金额重复挂载的问题。

### 4.4 把两种历史接到 R10 的候选行 { #candidate-history }

先分别聚合，再按各自的键关联。示例使用全局唯一商品 ID，`valid_order_items` 已选定打分前可用的版本，`attributed_search` 每个成熟曝光一行，点击和购买均为 0/1。`candidates` 保存当前请求通过硬过滤的候选。三个表使用同一套商品编码，查询归一化版本也要一致。

```sql
-- candidate_history
WITH sales AS (
    SELECT product_id, COUNT(DISTINCT order_id) AS item_orders
    FROM valid_order_items
    WHERE order_day >= :start_day AND order_day < :d
    GROUP BY product_id
), pairs AS (
    SELECT normalized_query, product_id,
           COUNT(*) AS impressions,
           SUM(click_label) AS clicks,
           SUM(order_label) AS converted
    FROM attributed_search
    WHERE exposure_day >= :start_day AND exposure_day < :d
    GROUP BY normalized_query, product_id
)
SELECT c.request_id, c.product_id, s.item_orders,
       COALESCE(p.impressions, 0) AS impressions,
       1.0 * p.clicks / p.impressions AS ctr,
       1.0 * p.converted / p.impressions AS exposure_cvr
FROM candidates c
LEFT JOIN sales s ON s.product_id = c.product_id
LEFT JOIN pairs p ON p.product_id = c.product_id
                 AND p.normalized_query = c.normalized_query
WHERE c.request_id = :request_id
```

假设第一个查询下的历史点击数分别为 300 和 40。用 `R10` 回放，D1 的历史列是 `(1000, 2000, 0.15, 0.05)`，D2 是 `(600, 500, 0.08, 0.02)`。这些列和先前算出的 `poi_match`、`category_match`、`bm25_title` 并排放在同一候选行。即使本次只展示 D1，打分前 D2 也能查历史，但它没有本次曝光的点击标签。

**试着把查询换成从未出现过的长句。** 两行的销量不变，查询曝光数变成 0，两个比率都是 `NULL`。这与曝光 500 次、无人购买得到的 0% 有什么区别？下一节继续看样本量如何影响可信度。

---

## 五、长尾 Query：搜索统计特征最大的挑战之一

下面比较同一商品 P1 在四个查询下的曝光数。纵轴取曝光数的以 10 为底的对数，位置 0 对应 1 次曝光。

~~~mermaid
xychart-beta
    x-axis "Query × Item" [Q1, Q2, Q3, Q4]
    y-axis "log10 曝光数" 0 --> 4
    bar [4, 2, 0.301, 0]
~~~

用户可以用无数种方式表达同一个需求。

如果直接按照原始 Query 进行统计，会产生大量低频甚至从未出现过的 Query-Item 组合。

例如：

| Query-Item | 曝光量 | 点击量 | CTR |
|--------|--------|--------|--------|
| Q1 × P1 | 10000 | 800 | 8% |
| Q2 × P1 | 100 | 8 | 8% |
| Q3 × P1 | 2 | 1 | 50% |
| Q4 × P1 | 1 | 1 | 100% |

如果直接将 CTR 输入模型，Q4 × P1 的历史表现似乎最好。

但它只有一次曝光。

**100% CTR 并不代表它比拥有10000次曝光、8% CTR 的商品更可靠。**

这就是统计特征的稀疏性问题。

---

## 六、贝叶斯平滑（Bayesian Smoothing）

这是今天最值得掌握的一个数学知识点。

普通 CTR：

$$
CTR=\frac{click}{impression}
$$

平滑后的 CTR：

$$
\boxed{
CTR_{smooth}=
\frac{click+\alpha}
{impression+\alpha+\beta}
}
$$

其中 $\alpha,\beta$ 可以理解为 Beta 分布的先验参数。

也可以写成更容易理解的形式：

$$
CTR_{smooth}=
\frac{click+m\mu}{impression+m}
$$

其中：

- $\mu$：先验平均 CTR。
- $m$：先验强度，相当于伪曝光数量。

假设先验 CTR 为8%，先验强度为100。

那么对于只有一次曝光、一次点击的商品：

$$
CTR_{smooth}=
\frac{1+100\times0.08}{1+100}
=\frac9{101}
\approx8.91\%
$$

原始 CTR 是100%，平滑后变成8.91%。

### CTR 贝叶斯平滑模拟器 { #ctr-smoothing }

<div class="fs-lab fs-ctr-lab" role="region" aria-labelledby="ctr-smoothing" data-ctr-smoothing>
  <form>
    <fieldset class="fs-ctr-controls" disabled>
      <div class="fs-lab-controls">
        <label class="fs-ctr-number">
          历史曝光数
          <input type="number" name="impressions" min="0" step="1" value="1" inputmode="numeric">
        </label>
        <label class="fs-ctr-number">
          历史点击数
          <input type="number" name="clicks" min="0" max="1" step="1" value="1" inputmode="numeric">
        </label>
        <div class="fs-lab-control">
          <label for="ctr-prior-rate">先验平均 CTR</label>
          <input id="ctr-prior-rate" type="range" name="priorRate" min="1" max="30" step="1" value="8">
          <output for="ctr-prior-rate" aria-hidden="true">8%</output>
        </div>
        <div class="fs-lab-control">
          <label for="ctr-prior-weight">先验强度 m</label>
          <input id="ctr-prior-weight" type="range" name="priorWeight" min="0" max="500" step="10" value="100">
          <output for="ctr-prior-weight" aria-hidden="true">100</output>
        </div>
      </div>
      <div class="fs-lab-presets"><button type="reset">重置参数</button></div>
    </fieldset>
  </form>
  <dl class="fs-ctr-results" aria-live="polite" aria-atomic="true">
    <div><dt>原始 CTR</dt><dd data-ctr-raw>100.00%</dd></div>
    <div><dt>平滑 CTR</dt><dd data-ctr-smoothed>8.91%</dd></div>
  </dl>
  <p class="fs-lab-summary" data-ctr-calculation>平滑计算 (1 + 100 × 8%) / (1 + 100)</p>
</div>

试试把曝光数改成 10,000，再把点击数改成 800。点击数会限制在有效曝光内。结果按百分比保留两位小数。零曝光时，先验强度大于零即可给出平滑值。

我们再观察一个例子，假设所有商品的原始 CTR 都是20%，先验 CTR 为8%。

~~~mermaid
xychart-beta
    x-axis "历史曝光数" ["5", "10", "50", "100", "500", "1000", "10000"]
    y-axis "CTR (%)" 0 --> 24
    line [20, 20, 20, 20, 20, 20, 20]
    line [8.57, 9.09, 12, 14, 18, 18.91, 19.88]
    line [8, 8, 8, 8, 8, 8, 8]
~~~

上方水平线是原始 CTR 20%，下方水平线是先验 8%，中间曲线是先验强度取 100 时的平滑结果。横轴用等距位置标出不同曝光档位。

可以看到：

- 曝光量越少，平滑结果越接近先验。
- 曝光量越多，平滑结果越接近真实观测 CTR。
- 先验强度越大，平滑作用越强。

这种方法不仅适用于搜索，也适用于推荐系统中的商品 CTR、CVR、用户转化率等统计特征。

实际应用中，先验参数可由训练期内的历史数据估计。下面用 Python 标准库复算本课例题。

~~~python
def smooth_ctr(impressions, clicks, prior_rate, prior_weight):
    total = impressions + prior_weight
    return (clicks + prior_rate * prior_weight) / total if total else None


samples = {"P1": (10000, 800), "P2": (10, 2), "P3": (1, 1)}
for product, (impressions, clicks) in samples.items():
    estimate = smooth_ctr(impressions, clicks, prior_rate=0.08, prior_weight=100)
    print(f"{product} {clicks / impressions:.2%} {estimate:.2%}")

assert smooth_ctr(0, 0, 0.08, 0) is None
assert round(100 * smooth_ctr(1, 1, 0.08, 100), 2) == 8.91
~~~

三行平滑结果依次为 8.00%、9.09% 和 8.91%。

---

## 七、多粒度统计与特征回退（Feature Backoff）

贝叶斯平滑能够解决低频统计不稳定的问题。

但如果某个 Query 从未出现过呢？

例如：

> 带小孩去上海迪士尼，想少排队，预算不要超过五百。

这个完整 Query 可能没有任何历史交互数据。

但我们可以通过 Day 5、Day 6 学过的 Query Understanding，将它拆解成：

```python
{
    "entity": "上海迪士尼",
    "intent": "景区门票购买",
    "audience": "亲子",
    "service": "快速通行",
    "budget": 500
}
```

然后构造不同粒度的统计特征。

### 多粒度统计特征回退体系

~~~mermaid
flowchart TD
    Pair["查询 × 商品"] --> Intent["意图 × 商品"]
    Pair --> Entity["实体 × 商品"]
    Intent --> Item["全量商品统计"]
    Entity --> Item
~~~

具体查询样本不足时，可以用更宽的意图或实体统计补足。它们仍稀疏时，使用同一搜索入口下的商品历史统计。训练时保留各层的曝光次数，便于模型区分统计值的可靠程度。

回退时只放宽分组键。例如把同一搜索入口的 Query × Item 点击率回退到该入口的 Item 点击率。第四章的全站订单量没有曝光分母，适合单独保留为销量特征。

这里有两种实现方式。

**方式 A：规则回退**

```python
if query_item_impression >= 100:
    ctr = query_item_ctr
elif intent_item_impression >= 100:
    ctr = intent_item_ctr
else:
    ctr = item_ctr
```

优点是简单、可解释。

缺点是阈值附近可能出现不连续的特征变化。

**方式 B：多粒度特征同时输入模型**

```python
features = [
    query_item_ctr,
    query_item_impression,
    intent_item_ctr,
    intent_item_impression,
    entity_item_ctr,
    entity_item_impression,
    item_ctr,
    item_impression
]
```

让 LambdaMART 或 DNN 自己学习在什么情况下应该信任哪一种统计特征。

我更建议你在 Travel Search MVP 中先尝试方式 B，同时保留平滑后的统计值和原始曝光数量。

估计这些统计量时，统一时间窗口、曝光分母与订单归因口径。

---

## 八、实时特征与离线特征如何分工？

这是一个很重要的工程问题。

我们不能把所有 Query-Item 特征都提前计算好，因为用户可能输入任意 Query。

| 特征 | 计算方式 | 原因 |
|---|---|---|---|
| 商品近30天销量 | 离线预计算 | 与当前 Query 无关 |
| 用户历史购买偏好 | 离线或近实时 | 更新频率可控 |
| Item Embedding | 离线预计算 | 商品塔独立编码 |
| Query Embedding | 在线计算或缓存 | 依赖当前 Query |
| BM25 Score | 检索时计算 | 依赖 Query-Item 匹配 |
| Dense Similarity | 在线计算 | 依赖当前 Query 向量 |
| Query-Item 历史 CTR | 离线或流式聚合 | 依赖历史交互 |
| 预算匹配 | 在线计算 | 依赖当前预算和价格 |
| 库存与实时价格 | 在线或近实时读取 | 时效性要求高 |

~~~mermaid
flowchart TD
    Logs["历史曝光与订单日志"] --> Batch["离线滚动统计与商品向量"]
    Batch --> Store["历史特征快照"]
    Request["在线查询与候选"] --> Match["计算实时匹配与约束特征"]
    Store --> Assemble["按请求组装候选特征"]
    Match --> Assemble
    Assemble --> Ranker["排序模型"]
~~~

历史聚合使用曝光时已经可获得的数据，线上读取匹配版本的历史特征，并结合当前查询、价格、库存计算请求侧特征。离线回放与线上服务应使用相同特征定义。

**Training-Serving Skew（训练与服务偏差）** 指训练数据和在线服务用了不同的特征口径或实现。

例如标题的离线重算和线上 Elasticsearch 如果使用不同的分词器、索引统计或字段，分数分布就可能错位。用固定请求和索引快照抽查线上线下的候选 ID、分数和缺失标记，再训练模型。

---

## 九、构建 LambdaMART 的训练宽表

现在将前面所有知识组合起来。

假设我们已经完成：

1. 曝光与订单归因。
2. 标签成熟检查与去重。
3. 历史统计特征构造。
4. Query-Item 匹配特征计算。
5. 特征时间对齐。

第四章的 `exposure_cvr` 是由历史购买标签算出的输入特征。下面的 LambdaMART 示例只选取平滑 CTR 演示历史统计，并使用独立的相关性标签。注意区分每行的输入和这次要预测的目标。

| qid | pid | BM25 | Dense | 平滑 CTR | 价格 | Label |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R01 | P1 | 18.6 | 0.72 | 8.00% | 399 | 1 |
| R01 | P2 | 15.2 | 0.96 | 9.09% | 459 | 2 |
| R01 | P5 | 16.8 | 0.68 | 8.00% | 359 | 0 |
| R02 | P1 | 17.1 | 0.82 | 8.33% | 399 | 2 |
| R02 | P2 | 11.4 | 0.73 | 8.00% | 459 | 0 |
| R02 | P5 | 16.1 | 0.85 | 8.00% | 359 | 1 |

教学样本以一次排序请求为组。标签 2 指满足主要搜索需求，1 指部分相关，0 指相关性低。预算与票种等硬约束在候选阶段处理。Label 来自合成相关性标注，可以标注未曝光的候选。若训练点击模型，则以实际曝光为单位，用成熟的点击标签定义 0 和 1。历史 CTR 由早于该次请求的可用统计快照计算。示例按时间从 R01、R02 训练，在之后独立的 R03 上演示推理。

安装 `pandas`、`lightgbm` 后可以独立执行下面的例子。两组训练请求各含三个候选，打印的组大小是 `[3, 3]`。这个玩具训练用于核对分组与特征输入。

~~~python
import lightgbm as lgb
import pandas as pd

columns = [
    "qid", "pid", "bm25", "dense_similarity", "rrf_score",
    "impressions", "clicks", "price", "fast_pass_match", "label",
]
rows = [
    ("R01", "P1", 18.6, 0.72, 0.032, 10000, 800, 399, 0, 1),
    ("R01", "P2", 15.2, 0.96, 0.031, 10, 2, 459, 1, 2),
    ("R01", "P5", 16.8, 0.68, 0.027, 100, 8, 359, 0, 0),
    ("R02", "P1", 17.1, 0.82, 0.032, 20, 2, 399, 0, 2),
    ("R02", "P2", 11.4, 0.73, 0.028, 50, 4, 459, 0, 0),
    ("R02", "P5", 16.1, 0.85, 0.030, 100, 8, 359, 0, 1),
    ("R03", "P1", 16.0, 0.78, 0.031, 100, 8, 399, 0, 1),
    ("R03", "P2", 15.7, 0.95, 0.030, 5, 1, 459, 1, 2),
    ("R03", "P5", 14.7, 0.70, 0.027, 50, 4, 359, 0, 0),
]
table = pd.DataFrame(rows, columns=columns)
table["query_item_ctr_smooth"] = (table["clicks"] + 8) / (table["impressions"] + 100)
features = [
    "bm25", "dense_similarity", "rrf_score", "query_item_ctr_smooth",
    "impressions", "price", "fast_pass_match",
]

train = table[table["qid"].isin(["R01", "R02"])].sort_values("qid", kind="stable")
holdout = table[table["qid"].eq("R03")]
groups = train.groupby("qid", sort=False).size().to_numpy()
assert groups.tolist() == [3, 3] and groups.sum() == len(train)

ranker = lgb.LGBMRanker(
    objective="lambdarank", n_estimators=12, num_leaves=4,
    min_child_samples=1, min_data_in_bin=1, random_state=42,
    n_jobs=1, verbosity=-1,
)
ranker.fit(train[features], train["label"], group=groups)
assert ranker.predict(holdout[features]).shape == (3,)
print(groups.tolist())
~~~

这里的 `qid` 对应请求 ID，用来分组。不同请求即使查询文本相同，也分别保存候选。Pointwise 目标逐行学习标签，Pairwise 在同一组里比较候选，Listwise 使用一组候选及其标签。评估也按请求算 NDCG，时间切分时把整组放到同一个集合。

---

## 十、LambdaMART 与 Cross-Encoder 的特征有什么区别？

这是为下一课做的铺垫。

??? note "仅用 LambdaMART"
    使用召回分数、结构化约束、商品属性与历史统计等特征进行精排，适合在可控延迟下融合多种信号。

??? note "仅用 Cross-Encoder"
    将查询和商品文本输入同一个编码器，由模型学习两段文本的细粒度交互。服务开销随候选量和序列长度增大。

??? note "Cross-Encoder 分数与 LambdaMART 联合"
    将深度语义相关性分数交给排序模型，与价格、票种、召回来源及统计特征共同使用。评分特征在训练与服务阶段需要来自一致的模型版本。

此外，还可以先用 LambdaMART 缩小候选集，再使用 Cross-Encoder 二次排序。

因此 Cross-Encoder 既可以是一个独立排序模型，也可以是精排模型的一个特征生产模块。

**LTR 是排序学习范式，Cross-Encoder 是模型架构，两者甚至不属于同一个分类维度。**

Cross-Encoder 本身也可以使用 Pointwise、Pairwise 或 Listwise 目标进行训练。

下一课会重点展开这个问题。

---

## Bad Case

- 「迪士尼附近的酒店」按景区 POI ID 等值过滤，可能把所有酒店都删掉。用景区坐标作锚点，再检查酒店距离。
- 商品标题或历史订单表现好，却属于另一个已确认的景点。检查各召回路是否都执行了 POI 硬过滤，重点抽查融合后的候选。
- 单次曝光得到的 100% CTR 可能把低频商品抬得过高。保留曝光数，使用平滑指标与较粗粒度的统计。
- 未进入某路 Top K 的候选若一律填 0，模型会把缺失分数误认为不相关。区分实际分值和召回来源。
- 从当天结束后的汇总表取上午曝光的历史特征，会把曝光后的行为放进模型输入。按曝光时点回放可用的快照。

## 随堂测试

假设用户搜索「上海迪士尼成人快速通行票」。

现在有三个候选商品：

| 特征 | P1 | P2 | P3 |
|--------|--------|--------|--------|
| BM25 | 18.6 | 14.2 | 12.1 |
| Dense Similarity | 0.75 | 0.96 | 0.93 |
| Query-Item 曝光量 | 10000 | 10 | 1 |
| Query-Item 点击量 | 800 | 2 | 1 |
| 成人票匹配 | 1 | 1 | 0 |
| 快速通行匹配 | 0 | 1 | 1 |
| 价格 | ¥399 | ¥459 | ¥299 |

假设先验 CTR 为8%，先验强度为100。

??? question "P1、P2、P3 的原始 CTR 和平滑 CTR 各是多少？"
    P1 为 $800/10000=8.00\%$、$(800+8)/(10000+100)=8.00\%$。P2 为 $2/10=20.00\%$、$(2+8)/(10+100)\approx9.09\%$。P3 为 $1/1=100.00\%$、$(1+8)/(1+100)\approx8.91\%$。

??? question "P3 的原始 CTR 为 100%，语义相似度也很高，应该怎样处理？"
    用户明确要求成人票。P3 是儿童票，应在精排前执行票种过滤。排序模型可以继续区分其余候选的相关性和通行服务。

??? question "P2 的 Query-Item 历史数据有限，可以补哪些统计特征？"
    可以使用意图与商品、景点实体与商品、商品整体的历史统计。保留对应的曝光量，并按同一归因口径计算 CTR 或转化率。

??? question "R10 有三个候选，为什么精排只有两行？若只曝光了 D1，能给 D2 标点击 0 吗？"
    U1 的所属 POI 与请求中已确认的景区不同，先过滤。D1 和 D2 共享一个排序请求 ID，分别打一条分。D2 没有曝光，点击结果不可观测。若任务有独立的相关性标注，可以用它为 D2 构造对应的相关性标签。

??? question "两个快速通行商品都匹配 POI 和品类，用哪三个交叉特征起步？"
    用 `poi_match`、`category_match` 和 `bm25_title`。前两列在本组都为 1，标题 BM25 能区分关键词命中不同的商品。如果标题也相同，可以继续检查用户指定的使用日期，并用价格、可用库存或历史转化等商品信号区分。未指定预算时，价格仍可以作为商品特征使用。

## 面试问题

- R10 的 D1 昨天在收藏夹成交，但没有匹配的搜索曝光。它会改变今天的商品销量、用户票种偏好和 Query × Item 转化率中的哪几项？
- LR 加了 `query_length`，同一请求的候选排名会变吗？GBDT 怎么利用它和标题匹配度的交互？
- 为什么同一个 POI 在「迪士尼门票」里可以做归属过滤，在「迪士尼附近的酒店」里却用来计算距离？
- 如何区分跨路召回后分数缺失、分数为零、没有进入 Top K 这三种情况？
- 怎样对齐线上和离线的查询归一化、打分实现、特征版本和快照可用时间？

## 项目实践

把本课的三行样例接到 [Travel Search MVP](../project.md)，先让候选、约束和特征能按请求回放。

| 优先级 | 实现内容 | 怎么验收 |
| --- | --- | --- |
| P0 | BM25 召回与硬过滤。给 LR 基线接入 `poi_match`、`category_match`、`bm25_title` 和商品价格 | 复算 R10。换成快速通行意图时，D1 与 D2 的品类匹配值互换。U1 不占用通过过滤的名额 |
| P1 | 增加向量或业务通道，合并去重并复核硬约束 | 查精排前的候选相关商品覆盖率和无效候选数，记录每路 Top K |
| P2 | 记录可复用的上游分数、来源和路内排名 | 在固定候选上做下面的特征消融 |
| P3 | 加入平滑 CTR 等统计特征，对比 LR、DeepFM 和 LambdaMART | 从合成曝光和订单中按时点取数，分别记录效果和计算开销 |

### 召回分数消融 { #recall-score-ablation }

| 实验 | 在同一个精排模型里输入什么 |
| --- | --- |
| A | P0 的业务匹配、标题 BM25 和商品属性 |
| B | A 加各路的上游分数，例如向量余弦相似度或词法召回的多字段分数，并使用明确的缺失编码。若召回分与 `bm25_title` 同定义、同覆盖，复用这个字段即可 |
| C | B 加命中的通道、路内排名和命中通道数 |

三组使用相同的候选、排序模型、请求级时间切分和标签。用独立测试集比较 [NDCG@10](day-14.md)，分别看明确景点、附近查询和长尾词，并记录计算耗时。不把召回覆盖率的变化归给精排特征，因为 A、B、C 看到的候选相同。另比较 LR、DeepFM 与 LambdaMART 时沿用同一批候选和分级评估标签，LR 与 DeepFM 可用 `label == 2` 作为二分类训练目标。合成日志用于验证实验和计算流程。

## 参考文献

- Apache Lucene 9.12.3，BM25 相似度的 IDF 变体、长度统计与默认参数。[BM25Similarity](https://lucene.apache.org/core/9_12_3/core/org/apache/lucene/search/similarities/BM25Similarity.html)
- Huifeng Guo 等，2017，介绍因子分解机与深度网络结合的点击率模型。[DeepFM](https://arxiv.org/abs/1703.04247)
- UC Berkeley，《STAT 238 — Bayesian Statistics》第八讲，2026。Beta–Binomial 后验均值及先验权重。[课程讲义](https://stat238.berkeley.edu/spring-2026/lectureeight238spring2026/)
- LightGBM 官方文档。查询分组与 `LGBMRanker.fit` 输入要求。[LGBMRanker](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html)
- Feast 官方文档。按样本时点连接历史特征的语义与约束。[Point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)
- Rodrigo Nogueira、Kyunghyun Cho，2019，使用 BERT 对查询与文档联合打分。[Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085)

## 下一课预告

[Day 17 — Cross-Encoder 与深度搜索精排](day-17.md)

下一课看 Cross-Encoder 如何联合读取 Query 和商品文本，以及它的分数如何接入精排。
