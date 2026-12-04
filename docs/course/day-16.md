---
lesson:
  day: 16
  status: ready
  minutes: 15
  summary: "用搜索匹配与历史统计构建 Query-Item 特征，复算贝叶斯 CTR 平滑，按请求组织排序宽表。"
---

# Day 16 — Query-Item 特征工程（Feature Engineering）

排序与评估 · 搜索特征体系、交叉特征、长尾统计与训练宽表

[Day 15.5](day-15-5.md) 从曝光和订单归因构造监督标签。本课从用户查询、候选商品、用户行为和上下文构造精排模型的输入。示例中的商品、查询、行为日志与数值均为合成数据。

尤其是下面三个问题：

- BM25、Dense Similarity、RRF Score 如何成为精排特征？
- Query-Item 历史统计特征为什么不能简单地通过增加一个 `GROUP BY query` 解决？
- LambdaMART 和 Cross-Encoder 使用的特征有什么区别？

---

## 一、搜索精排的完整特征体系

先回顾我们目前已经学完的搜索链路。

~~~mermaid
flowchart TD
    Query["用户查询"] --> Understand["解析实体、意图与约束"]
    Understand --> Retrieval["BM25、向量和业务召回"]
    Retrieval --> Fusion["RRF 融合并截断候选"]
    Fusion --> Features["提取查询与商品特征"]
    Features --> Rank["LambdaMART 或深度排序"]
    Rank --> Results["输出排序分数"]
~~~

查询理解为召回提供实体和约束。多路融合给出候选，特征提取将每个查询与候选商品组成一行，再由精排模型输出分数。

搜索精排可以统一表示为：

$$
Score=f_\theta(Q,I,U,C)
$$

其中：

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

搜索增加了用户主动表达的实时需求 Query。

而且 POI 不一定提前确定，可能需要通过 Query Understanding 识别出来。

---

## 二、六大类特征

假设用户搜索：

> 上海迪士尼成人快速通行票，500元以内。

### 2.1 基础特征

| 特征类型 | 特征名称 | 示例值 |
|--------|--------|--------|
| Query | query\_length | 19（保留逗号，去掉句末句号） |
| Query | intent\_type | 门票购买 |
| Query | budget | 500 |
| Query | target\_poi | 上海迪士尼 |
| Item | price | 399 |
| Item | order\_cnt\_30d | 1200 |
| Item | cvr\_7d | 0.08 |
| User | family\_tag | 1 |
| User | avg\_order\_price | 450 |
| Context | is\_weekend | 1 |
| Context | device\_type | Mobile |

这四类基础特征也常用于推荐。将查询和商品配对后，可以进一步表达当前需求与这个商品的匹配程度。

### 2.2 Query-Item 交叉特征

| 特征 | 计算方式 |
|--------|--------|
| bm25\_score | Query 与商品文本的 BM25 |
| dense\_similarity | Query 与 Item 的向量相似度 |
| poi\_match | 景区实体是否一致 |
| category\_match | 商品类别是否一致 |
| ticket\_type\_match | 成人票、儿童票是否匹配 |
| budget\_gap | 预算减商品价格，负值表示超预算 |
| query\_item\_ctr\_7d | 该 Query 下商品历史 CTR |
| query\_item\_cvr\_30d | 该 Query 下商品历史转化率 |

### 2.3 User-Item 交叉特征

例如：

- 用户历史购买过该景区的次数。
- 用户历史购买该类商品的次数。
- 用户价格偏好与当前商品价格的差异。
- 用户人群标签与商品适用人群的匹配程度。

**Query-Item 特征描述商品与当前需求的匹配程度，User-Item 特征描述商品与历史偏好的匹配程度。**

---

## 三、召回分数如何进入精排？

[BM25](day-04.md)、向量相似度和 [RRF](day-13.md) 分别提供词法匹配、语义匹配和融合信息。精排可以同时使用三者。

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

这里会出现一个问题：

P1 的 BM25 和 RRF 得分最高，但是 P2 更符合用户对快速通行的要求。

所以，我们不能仅依赖召回分数决定最终排序。

精排模型可以同时接收：

```python
features = [
    bm25_score,
    bm25_rank,
    dense_similarity,
    dense_rank,
    rrf_score,
    from_bm25,
    from_dense,
    from_business,
    poi_match,
    ticket_type_match,
    fast_pass_match,
    price,
    historical_cvr
]
```

其中 `from_bm25` 等字段就是 Day 13 讲过的召回来源特征。

### 一个容易忽略的工程细节

假设 P2 被 Dense 召回，但没有被 BM25 召回。

这是否意味着：

```python
bm25_score = 0
```

不一定。

它可能有一定的 BM25 得分，只是没有进入 BM25 的 Top100。

因此需要区分：

| 情况 | 含义 |
|--------|--------|
| BM25 = 0 | 实际计算结果为0 |
| BM25 = NULL | 没有计算或获取该分数 |
| from\_bm25 = 0 | 未进入 BM25 召回列表 |

可以保留缺失值及召回来源，也可以在候选集合较小时重新计算相关性特征。

另外，明确违反成人票、预算等硬约束的商品，应当优先过滤，而不是仅依赖模型降低其排序分数。

---

## 四、Query-Item 特征到底是什么维度？

聚合键决定统计特征对应的历史样本集合。

| 特征 | 聚合粒度 |
|--------|--------|
| 商品近7天订单数 | product\_id |
| 景区近7天订单数 | poi\_id |
| 用户近30天订单数 | uid |
| 景区下商品转化率 | poi\_id × product\_id |
| 搜索词历史转化率 | query |
| 搜索词下商品转化率 | query × product\_id |
| 搜索意图下商品转化率 | intent × product\_id |
| 搜索实体下商品转化率 | entity × product\_id |

把归一化后的查询词与商品 ID 组合起来，可以得到下面的聚合。

```sql
SELECT
    normalized_query,
    product_id,
    COUNT(*) AS exposure_cnt,
    SUM(click_label) AS click_cnt,
    SUM(order_label) AS order_cnt,
    SUM(click_label) * 1.0
        / COUNT(*) AS ctr,
    SUM(order_label) * 1.0
        / COUNT(*) AS exposure_cvr
FROM attributed_samples
WHERE d >= '${start_date}'
  AND d < '${sample_date}'
GROUP BY
    normalized_query,
    product_id;
```

这里假设样本已经完成归因、去重和标签成熟处理。

**但是，SQL 能够构造出这个特征，不代表这个特征具有足够的统计价值。**

这就是搜索特征工程中特别重要的长尾 Query 问题。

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

具体查询样本不足时，可以用更宽的意图或实体统计补足。它们仍稀疏时，使用商品全量历史统计。训练时保留各层的曝光次数，便于模型区分统计值的可靠程度。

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

例如离线训练时使用了某种 BM25 计算方式，但线上 ES 使用不同的分词器或 BM25 参数，最终模型输入分布就可能不一致。

因此不仅要防止昨天讲的特征穿越，还要保证线上和离线的特征计算口径一致。

---

## 九、构建 LambdaMART 的训练宽表

现在将前面所有知识组合起来。

假设我们已经完成：

1. 曝光与订单归因。
2. 标签成熟检查与去重。
3. 历史统计特征构造。
4. Query-Item 匹配特征计算。
5. 特征时间对齐。

最终可以得到如下训练宽表。

| qid | pid | BM25 | Dense | 平滑 CTR | 价格 | Label |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R01 | P1 | 18.6 | 0.72 | 8.00% | 399 | 1 |
| R01 | P2 | 15.2 | 0.96 | 9.09% | 459 | 2 |
| R01 | P5 | 16.8 | 0.68 | 8.00% | 359 | 0 |
| R02 | P1 | 17.1 | 0.82 | 8.33% | 399 | 2 |
| R02 | P2 | 11.4 | 0.73 | 8.00% | 459 | 0 |
| R02 | P5 | 16.1 | 0.85 | 8.00% | 359 | 1 |

教学样本以一次排序请求为组。标签 2 指满足主要搜索需求，1 指部分相关，0 指相关性低。预算与票种等硬约束在候选阶段处理。Label 来自合成相关性标注，历史 CTR 由早于该次请求的统计快照计算。示例按时间从 R01、R02 训练，在之后独立的 R03 上演示推理。对比 LR、DeepFM 和 LambdaMART 时，沿用同一候选集合、分组与评估标签。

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

注意这里 `qid` 只是排序分组标识，不是直接输入模型的数值特征。

如果不同用户搜索同一个 Query，但对应不同上下文和候选集合，通常应该按实际请求分组，而不是把这些候选商品全部混在一起。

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

## 面试问题

- 如何区分跨路召回后分数缺失、分数为零、没有进入 Top K 这三种情况？
- 怎样对齐线上和离线的查询归一化、打分实现、特征版本和快照可用时间？

## 项目实践

今天不需要新增复杂模型，先完善特征模块即可。

```text
travel-search-mvp/
├── retrieval/
│   ├── bm25.py
│   ├── dense.py
│   └── rrf.py
├── features/
│   ├── query_features.py
│   ├── item_features.py
│   ├── matching_features.py
│   ├── statistical_features.py
│   ├── smoothing.py
│   └── feature_builder.py
├── ranking/
│   └── lambdamart.py
└── data_pipeline/
    ├── attribution.py
    └── sample_builder.py
```

建议 MVP 第一版先使用以下特征：

| 特征模块 | 优先实现 |
|--------|--------|
| 词法匹配 | BM25、词项覆盖率 |
| 语义匹配 | Dense Similarity |
| 召回信息 | RRF Score、Rank、Source |
| 实体匹配 | POI、商品类目 |
| 约束匹配 | 价格、票种、日期 |
| 商品属性 | 价格、商品类型 |
| 历史统计 | 合成 CTR、CVR 及平滑值 |

其中历史 CTR、CVR 必须明确来自合成行为日志。它们可以用于验证特征工程、统计平滑和训练流程，但不能用于证明真实用户转化效果。

项目实践使用本文给出的合成数据和参数。

## 参考文献

- UC Berkeley，《STAT 238 — Bayesian Statistics》第八讲，2026。Beta–Binomial 后验均值及先验权重。[课程讲义](https://stat238.berkeley.edu/spring-2026/lectureeight238spring2026/)
- LightGBM 官方文档。查询分组与 `LGBMRanker.fit` 输入要求。[LGBMRanker](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html)
- Feast 官方文档。按样本时点连接历史特征的语义与约束。[Point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)
- Rodrigo Nogueira、Kyunghyun Cho，2019，使用 BERT 对查询与文档联合打分。[Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085)

## 下一课预告

[Day 17 — Cross-Encoder 与深度搜索精排](day-17.md)

下一课正式进入深度搜索排序，重点讲解：

- Bi-Encoder 与 Cross-Encoder 的本质区别。
- Transformer Self-Attention 如何实现 Query-Item 交互。
- Cross-Encoder 的输入张量、训练样本和 Loss。
- Cross-Encoder 与 LambdaMART 的串联及特征融合。
- ColBERT 的 Late Interaction。
- 推理延迟、Batch Size、QPS 与候选集规模的关系。

下一课会结合输入结构与候选规模，讨论深度精排的效果与计算成本。

今天最值得记住的一句话：

**搜索特征工程不是简单地在推荐宽表中增加一个 Query 维度，而是需要围绕实时意图匹配、长尾统计稀疏性和在线特征计算，重新设计整个特征体系。**

Day 16 完成！🫡
