---
chat_markdown: true
chat_labs: [slot-retrieval, slot-latency, slot-cache]
chat_optional_sections:
  "十一、LLM 抽槽如何进行训练？": "选读 · 领域 SFT 与知识蒸馏"
chat_references:
  - ids: [turn440780search0, turn440780search2]
    title: "OpenAI · Structured Outputs"
    url: https://openai.com/index/introducing-structured-outputs-in-the-api/
  - ids: [turn440780search7, turn440780search13]
    title: "Elasticsearch · 布尔查询"
    url: https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-bool-query
  - ids: [turn669476search0, turn669476search1]
    title: "DispatchQA"
    url: https://aclanthology.org/2025.emnlp-industry.154/
  - ids: [turn440780search1]
    title: "OpenAI · 延迟优化指南"
    url: https://developers.openai.com/api/docs/guides/latency-optimization
lesson:
  day: 21
  status: ready
  minutes: 15
  summary: "将旅游 Query 转为带硬约束和软偏好的槽位，连接实体链接与业务召回，复算抽槽及缓存的延迟开销。"
---

# Day 21 — LLM 抽槽与结构化 Query 理解

第六阶段 · LLM-enhanced Search &#124; 预计学习时间：10–15 分钟

正式进入 LLM 搜索阶段！今天我们先不急着做 Agent，而是研究大模型如何嵌入传统搜索系统的 Query Understanding 模块。

搜索系统为什么愿意为 LLM 抽槽承担额外延迟？这个问题涉及搜索质量与工程成本之间的取舍。

**传统 NER 主要解决「用户说了什么」，而 LLM 抽槽还能够解决「用户表达的内容之间有什么关系，以及这些内容应该如何转化为搜索条件」。**

但如果只是识别一个景区名称，调用大模型确实可能是一种资源浪费。

今天重点解决以下几个问题：

- LLM 抽槽相比 BERT-CRF 究竟强在哪里？
- 抽槽结果如何转换成 Elasticsearch 召回条件？
- 为什么搜索系统愿意承担 LLM 的推理延迟？
- NER 与 LLM 如何协同，而不是相互替代？
- Travel Search MVP 应该如何实现这个模块？

---

## 一、什么是抽槽（Slot Filling）？

[Day 5](day-05.md) 学习 NER 时，我们主要研究如何识别文本中的实体。

现在假设用户输入：

> 想带两个小孩去上海迪士尼玩，最好不用排队，人均500以内，下周六出发。

用户实际表达的是一组搜索条件，但这些条件散落在自然语言中。

抽槽就是把非结构化的自然语言，转换成搜索系统可以直接使用的结构化字段。

**原始 Query**

想带两个小孩去上海迪士尼玩，最好不用排队，人均500以内，下周六出发。

**LLM Slot Filling**

实体抽取 + 意图理解 + 关系判断 + 字段标准化

| Slot（槽位） | Value（槽值） |
| --- | --- |
| `poi_text` | 上海迪士尼 |
| `category` | `null`（没有明确指定门票或其他商品） |
| `adult_count` | `null` |
| `child_count` | 2 |
| `budget_max`、`budget_type` | 500、人均上限 |
| `date_text` | 下周六 |
| `fast_pass` | `preferred`（由「最好不用排队」推断） |

日期需要结合请求时间标准化；快速通行属于推断出的服务偏好，不能直接视为保证免排队。

这里尤其要注意两个细节：

第一，用户说带两个小孩，但没有说明有几个成人，所以 `adult_count` 应该是 `null`，而不是让 LLM 自行猜测。

第二，用户说的是「最好不用排队」，这更接近一个软偏好，而不是必须满足的硬约束。

**抽槽不只是提取关键词，而是在构建搜索请求的结构化语义表示。**

---

## 二、BERT-CRF 和 LLM 抽槽究竟有什么区别？

回顾 Day 5，我们当时学习的是 BIO 标注体系。

<figure class="fs-slot-figure" id="slot-model-comparison" aria-labelledby="slot-model-comparison-title">
  <figcaption id="slot-model-comparison-title">同一条查询的两条抽槽路径</figcaption>
  <p class="fs-slot-query">查询 <strong>上海迪士尼成人门票</strong></p>
  <div class="fs-slot-models">
    <section class="fs-slot-model" aria-labelledby="slot-bert-title">
      <h3 id="slot-bert-title">BERT-CRF</h3>
      <p>Token-level Classification · 序列标注</p>
      <ol class="fs-slot-model-stages">
        <li>Query 分词</li>
        <li>BERT 编码与 CRF 解码</li>
        <li>
          <strong>输出 BIO 标签</strong>
          <dl class="fs-slot-tokens" aria-label="分词与 BIO 标签">
            <div><dt>上海</dt><dd><code>B-POI</code></dd></div>
            <div><dt>迪士尼</dt><dd><code>I-POI</code></dd></div>
            <div><dt>成人</dt><dd><code>B-TICKET</code></dd></div>
            <div><dt>门票</dt><dd><code>B-CATEGORY</code></dd></div>
          </dl>
        </li>
      </ol>
      <p class="fs-slot-output-title">后处理合并实体</p>
      <dl class="fs-slot-model-output">
        <div><dt>POI</dt><dd>上海迪士尼</dd></div>
        <div><dt>Ticket Type</dt><dd>成人</dd></div>
        <div><dt>Category</dt><dd>门票</dd></div>
      </dl>
    </section>
    <section class="fs-slot-model" aria-labelledby="slot-llm-title">
      <h3 id="slot-llm-title">LLM</h3>
      <p>Conditional Generation · 条件生成</p>
      <ol class="fs-slot-model-stages">
        <li>System Prompt + Schema + Query</li>
        <li>Decoder-only Transformer</li>
        <li>
          <strong>逐 Token 自回归生成</strong>
          <div class="fs-slot-json-fragments">
            <code>{</code><span aria-hidden="true">→</span><code>"poi"</code><span aria-hidden="true">→</span><code>:</code><span aria-hidden="true">→</span><code>"上海迪士尼"</code><span aria-hidden="true">→</span><code>…</code>
          </div>
        </li>
      </ol>
      <p class="fs-slot-output-title">直接生成的结构化字段</p>
      <dl class="fs-slot-model-output">
        <div><dt>POI</dt><dd>上海迪士尼</dd></div>
        <div><dt>Ticket Type</dt><dd><code>adult</code></dd></div>
        <div><dt>Category</dt><dd><code>attraction_ticket</code></dd></div>
      </dl>
    </section>
  </div>
</figure>

图中的 BIO 分词和 JSON 生成片段均为教学示意，实际 Tokenizer 的切分可能不同。

对于这种简单 Query，两者最终的抽取效果可能非常接近。

真正的差距出现在复杂 Query 上。

| Query | 传统 NER 可以识别的内容 | LLM 可以进一步理解的内容 |
|--------|--------|--------|
| 迪士尼成人票 | 景区、票种 | 实体及商品类型 |
| 迪士尼五百以内 | 景区、500 | 价格上限 |
| 不要儿童票 | 儿童票 | 排除儿童票，而不是寻找儿童票 |
| 两大一小去迪士尼 | 数量、人群、景区 | 成人2人、儿童1人 |
| 两个人一共不超过1000 | 人数、金额 | 总预算1000，而非人均1000 |
| 迪士尼附近能看烟花的酒店 | 景区、酒店、烟花 | 酒店为目标商品，迪士尼为地理参照 |

注意，这些任务并非传统模型绝对无法完成。

通过 NER、关系抽取、意图分类、规则系统以及属性标准化，同样可以实现。

但随着 Query 表达形式越来越复杂，传统系统可能需要不断增加新的分类任务、规则以及训练样本。

**LLM 的优势之一，就是有机会通过一个统一的生成模型完成原本需要多个 NLP 模块协同完成的工作。**

---

## 三、为什么旅行搜索特别适合 LLM 抽槽？

旅行商品与普通电商商品有一个比较明显的区别：**用户需求具有很强的结构性和组合性。**

以景区门票为例：

| 槽位 | 可能的值 |
|--------|--------|
| POI | 上海迪士尼、北京环球影城 |
| Category | 门票、一日游、玩乐 |
| Crowd | 成人、儿童、老人、学生 |
| Date | 今天、明天、下周六 |
| Quantity | 两大一小、三人 |
| Budget | 人均500、总价1000 |
| Service | 快速通行、接送、讲解 |
| Exclusion | 不要购物、不要跟团 |

<figure class="fs-slot-figure" id="slot-travel-intent" aria-labelledby="slot-travel-intent-title">
  <figcaption id="slot-travel-intent-title">旅游搜索意图拆解 · 慕田峪长城</figcaption>
  <p class="fs-slot-query">查询 <strong>北京出发去慕田峪长城，两大一小，不要购物团，最好有酒店接送，总价1000以内。</strong></p>
  <table class="fs-slot-visual-table" aria-label="旅游查询原文与检索意图">
    <thead><tr><th scope="col">原文片段</th><th scope="col">结构化槽位</th><th scope="col">检索语义</th></tr></thead>
    <tbody>
      <tr><th scope="row">北京出发</th><td>出发地 · 北京</td><td>行程起点</td></tr>
      <tr><th scope="row">去慕田峪长城</th><td>目的地 · 慕田峪长城</td><td>目标景点</td></tr>
      <tr><th scope="row">两大一小</th><td>成人 2 人、儿童 1 人</td><td>人数与适用票种</td></tr>
      <tr><th scope="row">不要购物团</th><td>排除 · 购物团</td><td><strong>硬约束</strong></td></tr>
      <tr><th scope="row">最好有酒店接送</th><td>接送服务 · 酒店接送</td><td><strong class="fs-slot-preference">软偏好</strong></td></tr>
      <tr><th scope="row">总价1000以内</th><td>全团总预算 ≤ 1000</td><td><strong>硬约束</strong></td></tr>
    </tbody>
  </table>
</figure>

传统 NER 能识别「北京」「慕田峪长城」「1000元」「酒店」等实体。抽槽还要识别它们在查询里的角色，例如「酒店」指接送地点，目标商品仍是慕田峪长城的行程。

这就是 LLM 抽槽相比单纯实体识别的价值所在。

复杂的领域语义理解是考虑引入 LLM 抽槽的一个理由。具体选型要看目标查询集上的抽槽质量、召回表现和延迟。

---

## 四、LLM 抽槽的算法原理

传统 BERT-CRF 的任务是：

\[
P(y_1,y_2,\ldots,y_n\mid Q)
\]

其中 \(y_i\) 是每个 Token 对应的 BIO 标签。

而生成式 LLM 抽槽可以表示为：

\[
P(S\mid Q,P,\mathcal S)
\]

其中：

- \(Q\)：用户 Query。
- \(P\)：System Prompt 与抽槽规则。
- \(\mathcal S\)：预定义的输出 Schema。
- \(S\)：最终结构化抽槽结果。

对于自回归模型：

\[
P(S\mid Q,P,\mathcal S)
=
\prod_{t=1}^{T}
P(s_t\mid s_{<t},Q,P,\mathcal S)
\]

也就是说，模型需要逐个生成输出 Token。

例如：

```json
{
  "poi": "上海迪士尼",
  "ticket_type": "adult",
  "budget_max": 500
}
```

这些 JSON 字符、字段名和字段值都需要被模型生成。

这里就已经能够看出为什么 LLM 抽槽通常比传统 NER 慢了。

| 模型 | 推理方式 |
|--------|--------|
| BERT-CRF | Encoder 并行处理输入，进行序列标注 |
| Decoder-only LLM | Prefill 后逐 Token 自回归生成 |

BERT-CRF 也需要 Transformer 编码和 CRF 解码，但它不需要像生成式 LLM 一样逐 Token 生成整个 JSON。

---

## 五、Structured Output：如何保证 LLM 输出合法 JSON？

这是今天第一个重要的工程知识。

最简单的抽槽方式，就是在 Prompt 中告诉模型：

```text
你是一个旅游搜索Query解析器。

请从用户输入中抽取：
1. 景区名称
2. 商品类型
3. 成人数量
4. 儿童数量
5. 预算上限

只返回JSON。
未提及的字段返回null。
不要补充用户没有提供的信息。
```

这种方法可以工作，但是存在问题。

LLM 可能输出非法 JSON、错误字段名或者错误数据类型。

例如本应输出：

```json
{
  "adult_count": 2
}
```

实际却输出：

```json
{
  "adult_count": "两个人"
}
```

如果下游搜索服务需要整数，那么就会产生类型错误。

### 5.1 JSON Schema

我们可以事先定义输出结构：

```json
{
  "type": "object",
  "properties": {
    "poi": {
      "type": ["string", "null"]
    },
    "adult_count": {
      "type": ["integer", "null"]
    },
    "category": {
      "enum": [
        "ticket",
        "day_tour",
        "hotel",
        null
      ]
    }
  },
  "required": [
    "poi",
    "adult_count",
    "category"
  ],
  "additionalProperties": false
}
```

这就限制了字段名、字段类型以及可以生成的枚举值。

### 5.2 Constrained Decoding（约束解码）

同样的约束解码思路也可以用于生成式推荐。

正常 LLM 解码：

\[
P(v\mid h)=Softmax(z_v)
\]

约束解码则可以对不符合当前语法状态的 Token 进行 Mask：

\[
P'(v\mid h)=Softmax(z_v+M_v)
\]

其中：

\[
M_v=
\begin{cases}
0 & v\in V_{valid}\\
-\infty & v\notin V_{valid}
\end{cases}
\]

模型已经生成 `"category":`。当前字段只接受 `"ticket"`、`"day_tour"`、`"hotel"` 或 `null`。

<figure class="fs-slot-figure" id="slot-constrained-decoding" aria-labelledby="slot-constrained-decoding-title">
  <figcaption id="slot-constrained-decoding-title">约束解码示意 · 屏蔽前后的概率</figcaption>
  <table class="fs-slot-visual-table" aria-label="教学用候选概率">
    <thead><tr><th scope="col">候选值</th><th scope="col">原始概率</th><th scope="col">屏蔽后</th></tr></thead>
    <tbody>
      <tr><th scope="row"><code>"ticket"</code></th><td><span class="fs-slot-probability" style="--probability:24%">24%</span></td><td><span class="fs-slot-probability" style="--probability:40%">40%</span></td></tr>
      <tr><th scope="row"><code>"day_tour"</code></th><td><span class="fs-slot-probability" style="--probability:18%">18%</span></td><td><span class="fs-slot-probability" style="--probability:30%">30%</span></td></tr>
      <tr><th scope="row"><code>"hotel"</code></th><td><span class="fs-slot-probability" style="--probability:12%">12%</span></td><td><span class="fs-slot-probability" style="--probability:20%">20%</span></td></tr>
      <tr><th scope="row"><code>null</code></th><td><span class="fs-slot-probability" style="--probability:6%">6%</span></td><td><span class="fs-slot-probability" style="--probability:10%">10%</span></td></tr>
      <tr><th scope="row"><code>"flight"</code></th><td><span class="fs-slot-probability" style="--probability:40%">40%</span></td><td>0% · 已屏蔽</td></tr>
    </tbody>
  </table>
  <p class="fs-slot-figure-note">示例中合法候选的原始概率合计 60%。重新归一化后，<code>"ticket"</code> 的概率是 24% ÷ 60% = 40%。</p>
</figure>

为方便理解，将完整字段值简化为候选单位。实际约束解码作用于逐步生成的 Token。

OpenAI 的 Structured Outputs 就采用了基于 Schema 的约束生成机制，使正常完成的结构化输出遵循指定格式。citeturn440780search0turn440780search2

但是一定要注意：

**格式正确不代表语义正确。**

例如用户搜索上海迪士尼，LLM 却输出北京环球影城，即使完全符合 JSON Schema，也是一个严重的抽槽 Bad Case。

因此约束解码之后，仍然需要业务校验。对关键槽位保留查询原文片段，校验预算的单位、否定条件和约束强度，无法确定的字段留空。

---

## 六、Entity Linking：为什么抽槽之后不能直接召回？

从景区详情页进入搜索时，系统通常已经拿到了 POI ID，可以据此召回对应商品。[Day 6 的实体链接](day-06.md)

在通用搜索入口，系统需要先解析并链接实体。

用户可能输入：

| 用户输入 | 标准实体 |
|--------|--------|
| 上海迪士尼 | 上海迪士尼乐园 |
| 上海迪士尼乐园 | 上海迪士尼乐园 |
| 魔都迪士尼 | 上海迪士尼乐园 |
| Shanghai Disneyland | 上海迪士尼乐园 |

这些字符串最终都应该映射到商品库中的同一个 POI ID。

<div id="slot-entity-linking" markdown="1">

~~~mermaid
flowchart TD
    accTitle: 魔都迪士尼的实体链接和商品召回
    accDescr: LLM 从查询提取景区名。实体链接比较三个候选，选出分数为 0.98 的上海迪士尼乐园，用标准 ID POI_001 查询商品库。
    Query["Query · 魔都迪士尼成人票"]
    Extract["LLM 抽槽<br/>poi_text = 魔都迪士尼"]
    Candidates["Entity Linking · 候选打分<br/>上海迪士尼乐园 0.98<br/>香港迪士尼乐园 0.21<br/>东京迪士尼乐园 0.15"]
    Index["选中上海迪士尼乐园<br/>poi_id = POI_001<br/>用标准 ID 查询商品库"]
    Query --> Extract --> Candidates --> Index
~~~

</div>

ID 和相似度均为合成数据。

这个步骤可以使用实体别名词典、BM25、Embedding 相似度、地理上下文等技术。

注意，这里又用到了前面学习的传统召回算法。

**LLM 负责抽取实体，Entity Linking 负责将实体落到实际商品数据库。**

不要让 LLM 随意生成 POI ID，因为生成的 ID 可能根本不存在。

---

## 七、抽槽结果如何转换成 ES 召回条件？

这里把标准化的查询槽位接到旅游商品召回。

假设用户搜索：

> 上海迪士尼成人票，500以内，最好有快速通行。

最终标准化结果：

```json
{
  "poi_id": "POI_001",
  "category": "ticket",
  "ticket_type": "adult",
  "max_price": 500,
  "preferred_service": "fast_pass"
}
```

假设商品库如下：

### 抽槽结果 → 业务召回模拟器

固定条件：上海迪士尼、成人门票

最高预算 **¥**

> **滑块**
>
> 当前值不可用。
>
> **范围：** 300 至 800
>
> **步长：** 50

- 最好有快通
- 必须有快通
当前所选项不可用。

---

---

最终候选集合 · 按快通偏好优先展示

调整预算和快通约束，观察抽槽结果如何直接改变候选集合。

然后我们可以将这些槽位转换为 Elasticsearch DSL：

```json
{
  "query": {
    "bool": {
      "filter": [
        {"term": {"poi_id": "POI_001"}},
        {"term": {"category": "ticket"}},
        {"term": {"ticket_type": "adult"}},
        {"range": {"price": {"lte": 500}}}
      ],
      "should": [
        {
          "term": {
            "service": {
              "value": "fast_pass",
              "boost": 2.0
            }
          }
        }
      ],
      "minimum_should_match": 0
    }
  }
}
```

假设这些字段均采用合适的 ES Mapping。

ES 中的 `filter` 用于约束候选集合，而 `should` 可以用于非必需的相关性匹配和加分。如果用户说「必须有快通」，将快通条件移入 `filter`。citeturn440780search7turn440780search13

| Slot | 下游用途 |
|--------|--------|
| `poi_id` | ES filter |
| `ticket_type` | ES filter |
| `max_price` | ES range filter |
| `preferred_service` | ES should 或精排特征 |
| `excluded_category` | ES must\_not |

### 一个值得注意的地方

[Day 16](day-16.md#poi-filter) 讨论过 `poi_match` 什么时候可以用于召回前的硬过滤。

**高质量的抽槽与实体链接，正是实现这种召回阶段硬过滤的前提。**

如果 POI 已经明确识别并且链接置信度足够高，那么完全可以直接使用 `poi_id` 过滤。

但如果用户只搜索「环球影城」，系统无法确定是北京、大阪还是其他地点，此时贸然选择一个 POI 进行硬过滤，就可能造成严重的召回损失。

因此，抽槽质量会直接决定后续整个搜索链路的效果上限。

---

## 八、重点来了：LLM 抽槽的延迟到底有多高？

现在看 LLM 调用在搜索延迟中的占比。

假设搜索系统采用串行执行：

\[
T_{total}=
T_{QP}+T_{retrieval}+T_{ranking}+T_{rerank}
\]

如果 Query Processing 使用 LLM，那么：

\[
T_{LLM}\approx
T_{network}+T_{queue}
+T_{prefill}+T_{decode}
\]

其中：

| 阶段 | 含义 |
|--------|--------|
| Network | RPC 或 API 网络开销 |
| Queue | 等待推理资源 |
| Prefill | 处理 Prompt、Schema 和 Query |
| Decode | 逐 Token 生成抽槽结果 |

假设 LLM 输出 \(N\) 个 Token，平均每秒生成 \(R\) 个 Token。

可以粗略估算：

\[
T_{decode}\approx\frac{N}{R}
\]

### 8.1 搜索延迟模拟器

#### LLM 抽槽延迟计算器

JSON 输出长度 **Tokens**

> **滑块**
>
> 当前值不可用。
>
> **范围：** 10 至 200
>
> **步长：** 5

解码速度 **Tokens/s**

> **滑块**
>
> 当前值不可用。
>
> **范围：** 50 至 1000
>
> **步长：** 50

网络、排队、Prefill 等开销 **ms**

> **滑块**
>
> 当前值不可用。
>
> **范围：** 10 至 300
>
> **步长：** 10

传统召回与排序耗时 **ms**

> **滑块**
>
> 当前值不可用。
>
> **范围：** 30 至 300
>
> **步长：** 10

---

LLM 抽槽耗时

# ms

端到端搜索耗时

# ms

前置开销

LLM Decode

召回与排序

---

LLM 占总延迟比例

# %

简化的串行延迟估算。参数均为假设值，用于计算单次串行路径。P95/P99 应在固定负载下另行测量。

你可以尝试调整这些参数。

默认输出 100 个 Token，解码速率为 250 Token/s，因此解码约需 400 ms。加上 50 ms 前置开销和 100 ms 传统搜索耗时，端到端为 550 ms。

其中 LLM 占据了约82%的延迟。

**因此，Query Understanding 有可能成为整个搜索系统最耗时的模块。**

甚至比多路召回、RRF、LambdaMART 精排加在一起还慢。

### 8.2 为什么 LLM 抽槽仍然比 Cross-Encoder 全量精排容易接受？

这一点可以联系 Day 17。

假设一次搜索需要排序200个商品：

| 模型 | 每个搜索请求的处理次数 |
|--------|--------|
| LLM 抽槽 | 1 次 Query 解析 |
| Query 双塔 | 1 次 Query 编码 |
| Cross-Encoder | 200 个 Query-Item Pair |
| LambdaMART | 200 个结构化特征向量 |

LLM 抽槽的一个重要优势是，它通常只需要处理一次 Query，其计算规模不直接随候选商品数量增长。

假设业务流量为1000 QPS：

- 全量 LLM 抽槽：每秒1000个 Query 解析任务。
- 全量 Cross-Encoder 精排200个商品：每秒20万个 Pair。

当然，两者单次推理成本不同，不能直接根据次数判断哪种方案计算量更大。

但从系统架构上看，**LLM 放在 Query Understanding 层，只需进行一次复杂语义理解，就能够让后续所有召回与排序模块共享这个结果。**

这是一种比较有价值的计算成本分配方式。

---

## 九、工业系统为什么愿意承担这个延迟？

我认为主要存在四种可能的技术理由。

### 9.1 召回质量的提升无法完全依赖精排补救

假设传统 Query Understanding 将「两大一小」错误识别为三个成人。

那么召回阶段可能就已经把合适的亲子套餐筛掉了。

即使后面的 LambdaMART、DeepFM、Cross-Encoder 再强，也无法找回已经被过滤掉的商品。

因此，在 Query Understanding 阶段多花一些计算资源，可能比升级后面的精排模型更有价值。

### 9.2 LLM 不一定是几十亿甚至几百亿参数的大模型

经过领域微调的小参数语言模型也能承担结构化抽槽。

例如候选技术方案可以包括：

| 方案 | 特点 |
|--------|--------|
| BERT-CRF | 固定领域实体抽取 |
| 0.5B～1.5B LLM | 轻量结构化生成 |
| 3B～8B LLM | 更复杂的语义理解 |
| 大型通用 LLM | 高难度 Query 或离线教师模型 |

这些参数规模只是模型选型示例，实际延迟还取决于硬件、量化方式、Batch、上下文长度和推理框架。

EMNLP 2025 的工业界论文 DispatchQA 就专门研究了小语言模型将电商搜索 Query 转换成可执行结构化 API 调用的能力，并同时评估搜索相关性和端到端延迟。citeturn669476search0turn669476search1

因此，LLM 抽槽与大参数通用模型并不能直接画等号。

### 9.3 旅游搜索的热门 Query 可以缓存

例如：

```text
上海迪士尼门票
上海迪士尼成人票
北京环球影城门票
```

这些 Query 的抽槽结果可能被大量重复使用。

可以建立：

```python
cache_key = (
    normalized_query,
    locale,
    schema_version,
    model_version
)
```

缓存标准化抽槽结果。

假设缓存命中率为 \(h\)，那么：

\[
E[T_{QP}]=
hT_{cache}+(1-h)T_{LLM}
\]

#### Query 抽槽缓存收益模拟

假设缓存读取2ms，LLM 推理300ms

缓存命中率 **%**

> **滑块**
>
> 当前值不可用。
>
> **范围：** 0 至 100
>
> **步长：** 5

搜索请求 QPS

> **滑块**
>
> 当前值不可用。
>
> **范围：** 100 至 5000
>
> **步长：** 100

---

平均抽槽延迟

# ms

实际 LLM QPS

缓存命中 % LLM 推理 %

平均延迟的下降不代表 P99 同比例下降，缓存未命中的请求仍需承担完整推理成本。

这里还要注意两种缓存并不相同：

- **Result Cache**：直接复用抽槽结果，省去模型推理。
- **Prompt Cache / KV Cache**：复用部分 Prompt 的计算，主要减少重复 Prefill 开销。

此外，「明天」「下周六」「附近」等依赖动态上下文的 Query，不能不加区分地缓存最终标准化结果。

### 9.4 LLM 抽槽与其他召回任务可以部分并行

<figure class="fs-slot-figure" id="slot-parallel-timeline" aria-labelledby="slot-parallel-timeline-title">
  <figcaption id="slot-parallel-timeline-title">串行与部分并行的时间轴 · 假设耗时</figcaption>
  <div class="fs-slot-timeline" role="img" aria-label="串行先抽槽 300 ms，再召回 100 ms，总计 400 ms。部分并行同时启动抽槽和初步召回，分别在 300 ms 和 100 ms 结束。随后校验与补充检索耗时 30 ms，总计 330 ms。">
    <div class="fs-slot-time-axis"><span>0</span><span>100</span><span>200</span><span>300</span><span>400 ms</span></div>
    <div class="fs-slot-time-label"><strong>串行</strong><strong>400 ms</strong></div>
    <div class="fs-slot-time-track">
      <span class="fs-slot-time-bar fs-slot-time-bar--llm" style="grid-column:1 / 31">LLM 抽槽</span>
      <span class="fs-slot-time-bar fs-slot-time-bar--recall" style="grid-column:31 / 41">召回</span>
    </div>
    <div class="fs-slot-time-label"><strong>部分并行</strong><strong>330 ms</strong></div>
    <div class="fs-slot-time-track">
      <span class="fs-slot-time-bar fs-slot-time-bar--llm" style="grid-column:1 / 31">LLM 抽槽</span>
      <span class="fs-slot-time-bar fs-slot-time-bar--verify" style="grid-column:31 / 34"></span>
    </div>
    <div class="fs-slot-time-track">
      <span class="fs-slot-time-bar fs-slot-time-bar--recall" style="grid-column:1 / 11">初步召回</span>
    </div>
  </div>
  <p class="fs-slot-figure-note"><span class="fs-slot-time-key"></span>绿色为两条任务结束后的约束校验与必要的补充检索，共 30 ms。</p>
</figure>

两条并行任务按完成更晚的一条计时。示例中的初步召回用 100 ms，抽槽用 300 ms，因此总耗时是 $\max(300,100)+30=330$ ms。

也就是说，原始 Query 可以先发起 BM25 或 Dense Retrieval，同时启动 LLM 抽槽。

待抽槽完成后，再对初步候选进行筛选，或者根据结构化约束发起补充召回。

但必须注意，如果初步召回候选已经被 TopK 截断，那么仅仅进行后过滤可能导致结果不足，因此必要时仍然要补充检索。

---

## 十、NER 与 LLM 如何协同？

这部分是下一课 Query Routing 的铺垫。

我认为有三种值得了解的架构。

**方案 A：全量 LLM 抽槽**

```mermaid
flowchart LR
    Query["Query"] --> LLM["LLM"] --> Search["Search"]
```

工程链路统一，但所有缓存未命中的请求都承担 LLM 成本。

---

**方案 B：NER → LLM 级联**

```mermaid
flowchart TD
    Query["Query"] --> NER["NER + Rule"]
    NER -->|高置信度| Search["直接搜索"]
    NER -->|低置信度或复杂语义| LLM["LLM 补充抽槽"]
```

减少 LLM 调用量，但复杂请求需要额外承担前置 NER 开销。

---

**方案 C：Query Routing**

```mermaid
flowchart TD
    Router["轻量 Query Router"] -->|简单 Query| NER["NER / Rule"]
    Router -->|复杂 Query| LLM["LLM"]
```

提前分流，避免所有复杂请求先经过完整 NER，但需要保证 Router 准确性。

这三种方案并不存在绝对的优劣关系。

如果业务 Query 普遍复杂，小模型推理成本又足够低，那么全量 LLM 抽槽可能是合理的。

如果绝大部分 Query 只是景区名称、城市名称或简单商品类型，那么 NER + LLM 级联可能更划算。

OpenAI 官方的延迟优化指南也将减少不必要的 LLM 调用、缩短输出、并行执行任务等列为优化方向。citeturn440780search1

但是这里存在一个关键问题：

**我们如何判断某个 Query 是否真的需要 LLM？**

不能仅根据 Query 长度判断。

例如：

| Query | 长度 | 理解难度 |
|--------|--------|--------|
| 上海迪士尼乐园成人普通门票 | 较长 | 较简单 |
| 两大一小 | 很短 | 需要语义解析及上下文 |
| 不要跟团 | 很短 | 涉及否定约束 |
| Disneyland Shanghai Adult Ticket | 较长 | 可能比较简单 |

这个问题将在 [Day 22](day-22.md) 重点展开。

---

## 十一、LLM 抽槽如何进行训练？

如果直接使用通用模型进行 Prompt 抽槽，实际上不一定需要训练。

但是如果未来希望使用一个小模型部署，就可以构造领域 SFT 数据。

输入：

```text
请解析旅游商品搜索Query：

上海迪士尼两大一小，总预算1500以内
```

监督目标：

```json
{
  "poi": "上海迪士尼",
  "adult_count": 2,
  "child_count": 1,
  "budget_max": 1500,
  "budget_type": "total"
}
```

训练 Loss 就是标准的自回归交叉熵：

\[
L_{SFT}=
-\sum_{t=1}^{T}
\log P_\theta(s_t\mid Q,P,\mathcal S,s_{<t})
\]

通常可以只对目标输出部分计算监督损失。

数据来源可以是人工标注的搜索 Query、基于商品属性构建的合成 Query、大模型生成后经过校验的标注数据，或者脱敏后的业务日志。本文和 Travel Search MVP 使用合成或人工编写的教学查询。

这里就涉及 [Day 25 的知识蒸馏](day-25.md)。

大型 LLM Teacher

离线生成高质量抽槽数据

数据校验 + 人工抽查

Query → Structured JSON 数据集

**小模型 SFT**

低成本在线抽槽服务

这种方式属于基于教师生成结果的序列级蒸馏思路，不一定需要获取教师模型的 Logits，也可以用于闭源模型向开源小模型迁移。

---

## 十二、抽槽结果如何评估？

抽槽不能只看模型生成的 JSON 是否合法。

建议从四个层面评估。

| 层次 | 评估指标 | 作用 |
|--------|--------|--------|
| Slot-level | Precision、Recall、F1 | 单个槽位是否正确 |
| Query-level | Joint Goal Accuracy | 整个 Query 的槽位是否全部正确 |
| Search-level | Recall\@K、NDCG\@K、HCSR | 抽槽是否改善搜索相关性与硬约束满足率 |
| Engineering | P50、P95、P99、QPS | 线上推理成本 |

其中 Joint Goal Accuracy（JGA）比较值得了解。

假设一个 Query 有多个目标槽位，只要其中一个槽位错误，就认为整个结构化结果没有完全正确。

\[
JGA=\frac{1}{N}\sum_{i=1}^{N}
\mathbb{1}(\hat S_i=S_i)
\]

假设每个槽位的准确率都是95%，并且各槽位错误相互独立。

genui{"charts_widget_v2":{"content":{"chartType":"line","xKey":"slots","series":[{"dataKey":"accuracy","label":"\u5168\u90e8\u69fd\u4f4d\u6b63\u786e\u7684\u6982\u7387","valueSuffix":"%"}],"yAxisMin":40,"yAxisMax":100,"xAxisLabel":"\u69fd\u4f4d\u6570\u91cf","data":[{"slots":"1","accuracy":95},{"slots":"2","accuracy":90.25},{"slots":"3","accuracy":85.74},{"slots":"4","accuracy":81.45},{"slots":"5","accuracy":77.38},{"slots":"6","accuracy":73.51},{"slots":"8","accuracy":66.34},{"slots":"10","accuracy":59.87},{"slots":"15","accuracy":46.33}]}}}

理论示意：全部槽位正确的概率为 0.95 的槽位数量次方。真实槽位错误不一定独立。

这就是复杂 Query 的困难所在。

单个槽位准确率看起来很高，但是多个槽位组合之后，整条搜索请求的完全正确率可能明显下降。

而且不同槽位错误的影响并不相同。

- POI 抽错：可能导致所有候选商品都不相关。
- 预算抽错：可能导致相关商品被全部过滤。
- 软偏好抽错：可能只是导致排序不够理想。

因此，还可以针对关键槽位设置单独的评估指标，尤其关注错误硬过滤率。HCSR 与有结果率的定义见 [Day 14](day-14.md)。

**最终评价抽槽模型，不应该只看 NLP 指标，更要看它是否提升了下游搜索质量。**

---

## 十三、Travel Search MVP 应该怎么做？

Travel Search MVP 的主线采用 BM25、双塔、RRF 和排序基线。抽槽可以先作为 Query Understanding 的独立模块验证。

第一版只需要实现下面这条链路。

下面用 Pydantic 2 定义抽槽结构。所有字段都需要返回，未提及的字段用 `null`。

```python
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class QuerySlots(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    poi: str | None

    category: Literal[
        "ticket",
        "day_tour",
        "hotel"
    ] | None

    adult_count: int | None = Field(ge=0)
    child_count: int | None = Field(ge=0)

    budget_max: float | None = Field(ge=0)

    budget_type: Literal[
        "total",
        "per_person"
    ] | None

    fast_pass: Literal[
        "required",
        "preferred",
        "excluded"
    ] | None


slots = QuerySlots.model_validate({
    "poi": "上海迪士尼",
    "category": "ticket",
    "adult_count": None,
    "child_count": None,
    "budget_max": 500,
    "budget_type": None,
    "fast_pass": "preferred",
})
assert slots.adult_count is None and slots.fast_pass == "preferred"
print(slots.model_dump_json())
```

然后让 LLM 输出遵循这个 Schema，并交由下游模块进行处理。上面的合成例子可直接校验 `null` 字段和快通偏好，`budget_type` 未确认时保留为空。下游仍需核对原文里的预算单位和计价范围。

目录结构可以设计为：

```text
travel-search-mvp/
├── query_understanding/
│   ├── schema.py
│   ├── slot_extractor.py
│   ├── entity_linker.py
│   ├── validator.py
│   └── query_builder.py
├── retrieval/
│   ├── bm25.py
│   ├── dense.py
│   └── rrf.py
└── ranking/
    └── lambdamart.py
```

第一版的实现优先级：

| 模块 | 优先级 |
|--------|--------|
| Structured Output | P0 |
| Slot Schema | P0 |
| Entity Linking | P0 |
| 硬约束与软约束区分 | P0 |
| ES DSL 转换 | P0 |
| Query Result Cache | P1 |
| NER 与 LLM 级联 | P1 |
| 小模型 SFT | P2 |
| 模型量化与推理优化 | P2 |

实际上，你完全可以先使用全量 LLM 抽槽搭建 MVP，因为离线项目并没有真实生产环境中的高 QPS 压力。

之后再引入 Query Router，作为工程优化方向进行消融对比。

不必为了追求完整性，一开始就额外训练 BERT-CRF 和抽槽小模型。

本节的候选、分值和延迟参数均为合成教学数据。可先使用固定的槽位 JSON 验证检索条件和回退逻辑。

---

## 十四、今日可选思考题

假设一个旅游搜索的 Query Understanding 模块有以下一组模拟数据。

传统 NER 推理耗时

# 10 ms

LLM 抽槽耗时

# 300 ms

简单 Query 占比

# 80%

复杂 Query 占比

# 20%

| 模型 | 简单 Query 抽槽准确率 | 复杂 Query 抽槽准确率 |
|--------|--------|--------|
| NER + Rule | 98% | 65% |
| LLM | 99% | 92% |

**问题一：** 如果 Router 能够完美地识别简单与复杂 Query，且自身耗时忽略不计，那么混合方案的平均抽槽延迟和准确率分别是多少？相比全量 LLM 有什么优势？

**问题二：** 即使80%的 Query 走传统 NER，是否意味着 P95、P99 延迟也会大幅下降？

**问题三：** 如果 NER 抽取出了景区、预算、票种三个槽位，而且这三个槽位的置信度都很高，是否就意味着这个 Query 不需要 LLM 进一步处理？

第三题我觉得尤其值得思考，因为 **NER 可能对已经识别的实体非常有信心，却完全没有发现遗漏的约束。**

这恰恰是模型级联设计中非常棘手的问题。

??? question "展开三道题的答案"
    1. 理想 Router 直接分流且自身耗时忽略时，平均抽槽延迟为 $0.8	imes 10+0.2	imes 300=68$ ms，准确率为 $0.8	imes 98%+0.2	imes 92%=96.8%$。全量 LLM 为 300 ms 和 97.6%，这里换取了更低的平均延迟。
    2. 若每条快路径固定耗时 10 ms、慢路径固定耗时 300 ms，累计到 10 ms 只有 80% 的请求，因此 P95 和 P99 都是 300 ms。
    3. 已识别槽位的置信度反映这些预测是否可信。仍要检查原文是否包含未覆盖的否定、人数关系或服务要求，再判断是否需要调用 LLM。

## 面试问题

- 输出通过 JSON Schema 校验后，为什么还要检查查询原文和实体链接？
- 同时启动初步召回与抽槽时，为什么 Top K 截断后可能需要补充召回？

---

## 十五、Day 21 知识总结

| 知识点 | 掌握要求 |
|--------|--------|
| NER 与 LLM 抽槽的区别 | 重点掌握 |
| Structured Output / JSON Schema | 重点掌握 |
| Constrained Decoding | 理解原理 |
| Entity Linking | 重点掌握 |
| Slot → ES DSL | 重点掌握 |
| 硬约束与软约束 | 重点掌握 |
| Prefill 与 Decode 延迟 | 掌握 |
| Result Cache 与 Prompt Cache | 掌握区别 |
| 小模型 SFT 与蒸馏 | 初步了解 |
| Slot F1 与 JGA | 掌握 |

## 参考文献

- OpenAI，2024，介绍 Schema 约束生成及适用范围。[Introducing Structured Outputs in the API](https://openai.com/index/introducing-structured-outputs-in-the-api/)
- Joachim Daiber 等，EMNLP 2025 Industry Track，评估小模型将电商搜索查询转换为结构化 API 调用时的相关性和延迟。[DispatchQA](https://aclanthology.org/2025.emnlp-industry.154/)
- Elasticsearch 官方文档，说明布尔查询里各类条件对匹配与计分的影响。[Boolean query](https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-bool-query)

## 下一课：Day 22 — Query Routing 与模型级联

[工程补充 Day 21.5 · Elasticsearch 索引构建与数据工程](day-21-5.md)

[进入 Day 22](day-22.md)

下一课将继续深入你最关心的延迟问题。

我们会重点学习 Query Complexity Classification、置信度校准、Early Exit、Cascade、Router 训练标签构造、效果与延迟之间的 Pareto Frontier，以及如何在保证 P95/P99 的情况下提高搜索质量。

尤其是一个很有意思的算法问题：

**如果我要训练一个模型来判断当前 Query 是否需要调用 LLM，那么这个 Router 的训练 Label 应该如何构造？**

它的 Label 不应该简单地定义为「长 Query」或者「复杂 Query」，而应该与调用 LLM 后实际获得的增量收益相关。

这个问题下一课重点讲。

Day 21 完成！🫡
