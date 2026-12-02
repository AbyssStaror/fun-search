---
chat_markdown: true
lesson:
  day: 15
  status: ready
  minutes: 15
  summary: "用同一查询内的候选理解 Pointwise、RankNet 和 LambdaMART，运行分组排序训练。"
chat_references:
  - title: "Burges，2010"
    url: https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/
    ids: [turn394269search0, turn394269search47]
  - title: "XGBoost 排序教程"
    url: https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html
    ids: [turn394269search1, turn485454view2, turn394269search48]
  - title: "LightGBM LGBMRanker"
    url: https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html
    ids: [turn485454view0, turn311627view0]
  - title: "LightGBM 排序参数"
    url: https://lightgbm.readthedocs.io/en/stable/Parameters.html#lambdarank_truncation_level
    ids: [turn394269search7, turn394269search8, turn394269search2]
chat_optional_sections:
  "七、搜索精排的模型选择与级联": "展开模型选择与级联"
---

# Day 15 — Learning to Rank（LTR）：从 LR 精排到 LambdaMART

排序与评估 · 约 15 分钟

Learning to Rank（LTR，学习排序）用同一请求的候选和监督标签学习打分。读完本课，你可以从 LR 的逐条概率预测出发，解释 RankNet 如何训练商品对，以及 LambdaMART 如何用排序指标变化量调整梯度。

## 一、先理解 LTR：分类问题和排序问题有什么区别？

在一个合成旅游货架上，先用逻辑回归（LR）预测给定样本特征的订单概率。

\[
P(order=1\mid x)
\]

也就是根据用户、POI、商品等特征，预测这个商品是否会产生订单。

以下分数是教学输入。

| 商品 | LR 预测订单概率 |
|--------|--------|
| P1 | 0.18 |
| P2 | 0.12 |
| P3 | 0.09 |
| P4 | 0.04 |

然后按照预测分数排序。

这是一种典型的 Pointwise 思想：每条样本独立预测一个分数。

但这里存在一个问题：

**模型预测概率准确，不代表排序指标一定最优。**

举个例子：

用户搜索「上海迪士尼成人快速通行票」。

模型给出：

| 商品 | 真实相关性 | 预测分数 |
|--------|--------|--------|
| P1 成人普通门票 | 1 | 0.95 |
| P2 成人快速通行票 | 3 | 0.80 |
| P3 儿童快速通行票 | 0 | 0.70 |
| P4 成人快速通行套餐 | 3 | 0.60 |

模型把 P1 排在 P2 前面，但实际上 P2 更符合 Query。

如果只训练模型预测点击或转化，模型并不一定会主动关注这个排序错误对 NDCG 的影响。

这就是 LTR 想要解决的问题：

**不只是预测每个商品的分数，而是直接优化一组商品的相对排序质量。**

---

## 二、LTR 的三种范式

LTR 通常分为三类：

**1\. Pointwise** (你已经做过)

每条 Query-Item 样本独立学习一个分数。

\[
f(q,d)\rightarrow score
\]

常见方法：LR、回归模型、分类模型。

---

**2\. Pairwise**

直接学习两个商品之间谁应该排在前面。

\[
P(d_i\succ d_j\mid q)
\]

常见方法：RankNet、LambdaRank。

---

**3\. Listwise**

直接从一个 Query 对应的整个候选列表出发，优化列表的排序质量。

\[
L(List_q)
\]

代表方法有 ListNet、ListMLE。LambdaMART 在同一请求内计算商品对的梯度，并引入列表指标的变化量。

注意：这些范式描述的是训练目标和样本组织方式，并不意味着每个模型只能属于一种严格互斥的实现形式。

接下来我们逐个理解。

## 三、Pointwise：逐条预测分数

先以二值标签示范逐条学习。假设同一查询返回四个商品，每一行的标签表示是否点击。

| 商品 | 点击标签 | 模型预测 |
|--------|--------|--------|
| P1 | 1 | 0.90 |
| P2 | 1 | 0.75 |
| P3 | 0 | 0.30 |
| P4 | 0 | 0.20 |

Pointwise 模型分别对每个商品进行预测。

例如 LR：

\[
\hat y=\sigma(w^Tx+b)
\]

通过交叉熵损失：

\[
L=-[y\log\hat y+(1-y)\log(1-\hat y)]
\]

优化模型参数。

### Pointwise 的优缺点

优点：

- 训练简单。
- 样本构造容易。
- 可以预测点击率、转化率等概率。
- 容易和现有分类模型结合。

缺点：

- 每个商品独立训练，没有直接学习商品之间的相对关系。
- 训练目标与 NDCG 等排序指标不完全一致。
- 对同一个 Query 下的候选商品列表结构利用不足。

上式的交叉熵用于二值标签。处理 0–3 级相关性时，可以设立逐条回归或多分类基线，再用查询级指标衡量列表。

## 四、Pairwise：学习两个商品之间的相对顺序

现在换一个思路。

用户搜索：

> 上海迪士尼成人快速通行票

人工标注：

| 商品 | Label |
|--------|--------|
| P1 成人快速通行票 | 3 |
| P2 成人快速通行套餐 | 3 |
| P3 成人普通门票 | 1 |
| P4 儿童快速通行票 | 0 |

Pairwise 不再单独预测每个商品的相关性，而是构造商品对。

例如：

\[
P1\succ P3
\]

\[
P1\succ P4
\]

\[
P2\succ P3
\]

\[
P2\succ P4
\]

也就是说，模型需要学习：

**在同一个 Query 下，为什么 P1 应该排在 P3 前面？**

### 4.1 RankNet

RankNet 是经典的 Pairwise 排序模型。

它首先分别计算两个商品的分数：

\[
s_i=f(x_i)
\]

\[
s_j=f(x_j)
\]

然后将两个分数的差值转换成概率：

\[
P_{ij}=
\frac{1}{1+e^{-\sigma(s_i-s_j)}}
\]

其中 \(P_{ij}\) 表示模型给出的排序偏好概率，\(\sigma>0\) 控制分差对概率的影响。

如果 i 的相关性更高，那么希望：

\[
P_{ij}\rightarrow1
\]

损失函数：

\[
L_{ij}=-\log P_{ij}
\]

展开：

\[
L_{ij}=\log(1+e^{-\sigma(s_i-s_j)})
\]

这就是 Pairwise Logistic Loss。

### 4.2 为什么 Pairwise 比 Pointwise 更关注排序？

假设：

| 商品 | Label | Score |
|--------|--------|--------|
| P1 | 3 | 0.6 |
| P2 | 1 | 0.8 |

Pointwise 关注的是两个预测值与各自标签之间的差距。

Pairwise 则直接关注：

\[
s_1>s_2
\]

当前排序把 P2 放在前面。取分差缩放系数为 1，则 P1 对 P2 的损失为 \(\log(1+e^{0.2})\approx0.798\)。提高 P1 和 P2 的分差会降低损失。

这就是 RankNet 的基本思想。

不过，RankNet 的损失主要关注商品对的相对顺序，并不天然知道某次交换对 NDCG\@10 的影响有多大。

于是就有了 LambdaRank。

---

## 五、LambdaRank：为什么要引入 NDCG？

这是理解 LambdaMART 的关键。

假设一个 Query 有三个商品：

| 商品 | Label | 当前排名 |
|--------|--------|--------|
| P1 | 0 | 1 |
| P2 | 3 | 2 |
| P3 | 1 | 3 |

当前排名显然不合理。

我们希望 P2 排在 P1 前面。

但还有一个问题：

如果我们交换第一名和第二名，与交换第九名和第十名，对 NDCG 的影响一样吗？

显然不一样。

**搜索系统通常更重视前排位置，所以排序优化也应该重视对前排影响更大的错误。**

### 5.1 交换两个商品会产生多大的 NDCG 变化？

定义：

\[
G(rel)=2^{rel}-1
\]

\[
D(rank)=\frac{1}{\log_2(rank+1)}
\]

计算 NDCG\@K 时，令折扣 \(D_K(r)=D(r)\)（\(r\le K\)），超过 K 的位置取 0。交换商品 i 和 j 的排名带来的绝对变化量为：

\[
\left|\Delta\mathrm{NDCG}_{ij}@K\right|=
\frac{|G_i-G_j|\cdot |D_K(r_i)-D_K(r_j)|}{\mathrm{IDCG}@K}
\]

例子中的等级顺序是 \([0,3,1]\)。在 \(K=3\) 时，理想序列 \([3,1,0]\) 的 DCG 为 \(7+1/\log_2 3\approx7.631\)。把第二名的 3 级商品和第一名的 0 级商品交换，DCG 增加 \(7(1-1/\log_2 3)\approx2.583\)，NDCG 增加约 0.339。相同等级的商品交换时，分子为 0。

全组的 \(\mathrm{IDCG}@K=0\) 时，跳过该组的这个计算。

### 5.2 LambdaRank 的核心改进

RankNet 的梯度主要由两个商品的分数差决定。

LambdaRank 则进一步乘上：

\[
|\Delta NDCG_{ij}|
\]

直观上：

\[
\boxed{
Lambda_{ij}\propto
|\Delta NDCG_{ij}|
\times PairwiseGradient_{ij}
}
\]

这意味着模型会更加重视那些对最终排序指标影响较大的错误。

它不是简单地要求所有商品对都排对，而是让训练更加关注对 NDCG 有价值的商品对。

这就是 LambdaRank 最有价值的地方。

---

## 六、LambdaMART：今天的主角

终于来到你最关心的模型了。

先看它的名字：

\[
\boxed{LambdaMART=LambdaRank+MART}
\]

其中：

- LambdaRank：利用排序指标变化量构造梯度。
- MART：基于梯度提升的回归树集成方法，也就是 GBDT 一类模型。

因此 LambdaMART 本质上是：

**使用 LambdaRank 的排序梯度，训练一组 GBDT 回归树，让模型逐步学习更好的商品排序分数。**

微软研究院的 Chris Burges 在2010年的技术报告中系统总结了这套方法。报告也记录了 LambdaMART 集成模型在 Yahoo Learning to Rank Challenge 中取得的成绩。citeturn394269search0turn394269search47

### 6.1 它到底怎么训练？

假设一个 Query 有100个候选商品，每个商品有几十到几百个特征。

例如：

| 特征 | 含义 |
|--------|--------|
| BM25 Score | Query 与商品文本匹配程度 |
| Dense Score | Query 与商品向量相似度 |
| Title Match | 标题是否命中 Query |
| Category Match | 商品类别是否匹配 |
| Price | 商品价格 |
| Popularity | 商品热度 |
| Historical CVR | 历史转化率 |
| POI Match | 景点是否匹配 |

LambdaMART 的训练过程可以理解为：

#### LambdaMART 训练流程

**输入 Query-Item 特征**

一个 Query 对应一组候选商品

**当前 GBDT 计算排序分数**

每个商品获得一个 score

**同一 Query 内构造商品对**

比较预测排序与真实相关性

**计算 Lambda 梯度**

结合 Pairwise Loss 与 ΔNDCG

**训练新的回归树**

拟合当前排序梯度，修正分数

**多轮 Boosting，最终得到排序模型**

我们可以将它理解为一个不断纠错的过程：

1. 第一轮树模型给所有商品打分。
2. 发现 P1 排在 P2 前面，但 P2 的相关性更高。
3. 根据两个商品的分数差、相关性差异以及交换排名带来的 NDCG 变化，计算 Lambda 梯度。
4. 新的回归树学习这些梯度。
5. 多轮迭代之后，最终模型逐渐学会更合理的排序。

### 6.2 为什么用 GBDT，而不是神经网络？

这是一个很关键的问题。

GBDT（梯度提升决策树）在结构化特征上的特点包括：

- 对数值特征和类别编码特征都比较友好。
- 可以自动学习非线性特征关系。
- 不需要大量特征归一化和复杂 Embedding 结构。
- 对中等规模的结构化数据非常有竞争力。
- 推理速度较快，部署相对简单。

例如：

```text
如果：
BM25_score > 10
AND price < 300
AND category_match = 1
AND historical_CVR > 0.1

那么：
提高商品排序分数
```

当然，真实的 GBDT 不会只学习这么简单的规则，它会通过大量树的组合学习复杂的特征交互。

这正是 LambdaMART 在搜索排序中特别有价值的地方。

### 6.3 它是不是还在工业界使用？

是的，而且不是只存在于历史论文中。

我核对了目前主流框架的官方实现：

| 框架 | 排序实现 |
|--------|--------|
| LightGBM | `LGBMRanker`，默认目标为 `lambdarank` |
| XGBoost | `rank:ndcg`，基于 LambdaMART |
| CatBoost | `CatBoostRanker`，提供 YetiRank 等排序目标 |

LightGBM 还提供 `lambdarank_truncation_level`，专门控制训练时对前排结果的关注程度，并与目标 NDCG\@K 相关。citeturn394269search7turn394269search8

XGBoost 官方文档也明确将 `rank:ndcg` 定义为基于 LambdaMART 的排序目标。citeturn394269search1

所以，LambdaMART 的确是一个非常值得掌握的工业级排序基线。

---

## 七、搜索精排的模型选择与级联

模型选择取决于监督信号、可用特征、候选规模和延迟预算。

### 7.1 搜索和推荐的特征结构不完全相同

推荐系统通常需要处理：

- 用户长期兴趣。
- 用户近期行为序列。
- 用户与商品的交互历史。
- 多场景上下文。
- CTR、CVR、GMV 等多目标。

这些数据天然具有复杂的序列关系和高维稀疏交互。

因此，DIN、DIEN、DCN、DeepFM、MMoE 等模型有发挥空间。

搜索则有一个非常重要的输入：

**Query。**

搜索排序通常有大量直接描述 Query 与 Item 关系的特征：

- Query 与标题的 BM25 分数。
- Query 与商品描述的语义相似度。
- Query 与商品类目的匹配程度。
- 实体是否完全匹配。
- 价格、日期、库存约束是否满足。
- 历史点击率、转化率等行为特征。

这些特征经过合理构造之后，GBDT 往往就能表现得很好。

### 7.2 LambdaMART 能处理复杂的特征交互

你可能觉得 GBDT 很原始，但不要低估它的特征组合能力。

例如：

```text
BM25 Score
      +
Dense Similarity
      +
Price Match
      +
Category Match
      ↓
LambdaMART
      ↓
Final Ranking Score
```

它可以学习：

- 当 BM25 很高、Dense 也很高时，提高排序分数。
- 在已满足成人票限制的候选中，结合语义和词项匹配判断套餐内容。
- 当 Query 明确包含品牌名称时，提高精确词项匹配的权重。
- 在预算内学习价格偏好。明确的最高预算先由过滤环节执行。

这些复杂的非线性决策不一定需要神经网络才能完成。

### 7.3 推理延迟和部署成本

假设一个搜索请求经过：

```text
Query Understanding
       ↓
BM25 + Dense Retrieval
       ↓
RRF
       ↓
Top 200 Candidate
       ↓
精排
```

精排模型需要对200个候选商品进行计算。

如果使用一个复杂的 Transformer Cross-Encoder，就需要对每个 Query-Item Pair 进行联合编码。

计算量和推理延迟都会明显增加。

而 LambdaMART 可以直接处理预先计算好的 Query-Item 特征，推理成本通常较低。

这对高 QPS 的搜索业务非常重要。

### 7.4 数据量与监督信号

深度模型并不天然优于 GBDT。

如果：

- 搜索 Query 数量有限；
- 用户点击和订单数据稀疏；
- Query-Item 特征已经比较充分；
- 缺少高质量相关性标注；

那么复杂神经网络未必能充分发挥优势。

LambdaMART 在结构化特征和中等规模监督数据上，往往是非常强的基线。

### 7.5 复杂模型并没有消灭 LambdaMART

实际上，现代搜索系统完全可以采用级联架构：

#### 现代搜索排序的级联结构

**多路召回**

BM25 + Dense + Business

**第一阶段精排：LambdaMART / GBDT**

数百个候选 → 数十个候选

**第二阶段精排：神经网络 / Cross-Encoder**

更深层的 Query-Item 语义交互

**业务重排**

多样性、价格、人群和规则

这并不是所有公司的固定架构，但它说明一个重要问题：

**GBDT 和深度模型并不是非此即彼，可以在不同阶段发挥各自优势。**

因此，我不认为 LambdaMART 是落后的模型。它的价值在于成本、效果、可解释性和排序目标之间的平衡。

搜索精排还可以用 Cross-Encoder 对查询和商品做联合编码，也可以引入用户序列。比较时，在同一批候选和相同标签上同时测 NDCG、首个相关结果和推理延迟。

## 八、真正上手：用 LightGBM 训练 LambdaMART

我建议你至少掌握一次实际训练流程。

假设我们在 Travel Search MVP 中构建了这样的训练数据：

| query\_id | product\_id | BM25 | Dense | Price Match | Label |
|--------|--------|--------|--------|--------|--------|
| Q1 | P1 | 0.95 | 0.71 | 1 | 3 |
| Q1 | P2 | 0.75 | 0.92 | 1 | 3 |
| Q1 | P3 | 0.60 | 0.80 | 0 | 0 |
| Q2 | P4 | 0.90 | 0.50 | 1 | 2 |
| Q2 | P5 | 0.40 | 0.85 | 1 | 1 |
| Q2 | P6 | 0.20 | 0.30 | 0 | 0 |

注意：

- `query_id`：分组标识。
- `product_id`：商品标识，不进入特征矩阵。
- Label：商品对当前 Query 的相关性等级。
- 其他列：Query-Item 特征。

### 8.1 最关键的是 Group

上面数据有两个 Query：

```python
group = [3, 3]
```

表示：

- 第一个 Query 有3个商品。
- 第二个 Query 有3个商品。

如果数据中有10000个 Query，就需要按照 Query 分组，提供每组的样本数量。

LightGBM 官方文档明确要求：

\[
\sum group_i=N
\]

即所有分组的样本数量之和必须等于总样本数量。并且同一个 Query 的样本必须连续排列。citeturn485454view0turn311627view0

### 8.2 训练代码

安装可选依赖 `python -m pip install "lightgbm==4.6.0" scikit-learn`。代码直接使用上表的 Q1、Q2 训练，并留一个独立的查询 Q3 验证。各列按表中顺序保存。

~~~python
import lightgbm as lgb
import numpy as np

x_train = np.array([
    [0.95, 0.71, 1], [0.75, 0.92, 1], [0.60, 0.80, 0],
    [0.90, 0.50, 1], [0.40, 0.85, 1], [0.20, 0.30, 0],
])
y_train = [3, 3, 0, 2, 1, 0]
train_group = [3, 3]

x_valid = np.array([[0.20, 0.34, 0], [0.58, 0.72, 1], [0.89, 0.85, 1]])
y_valid = [0, 1, 3]
valid_group = [3]

ranker = lgb.LGBMRanker(
    objective="lambdarank",
    n_estimators=20,
    num_leaves=4,
    min_child_samples=1,
    min_data_in_bin=1,
    label_gain=[0, 1, 3, 7],
    random_state=0,
    n_jobs=1,
    verbosity=-1,
)
ranker.fit(
    x_train, y_train, group=train_group,
    eval_set=[(x_valid, y_valid)],
    eval_group=[valid_group],
    eval_at=[1, 3],
)
scores = ranker.predict(x_valid)
assert scores.shape == (3,) and np.isfinite(scores).all()
print(scores.shape)  # (3,)
~~~

`label_gain=[0,1,3,7]` 把相关性等级转换为与 Day 14 一致的指数增益 \(2^{rel}-1\)。`eval_at` 设置验证指标的截断位置。输出是三个用于排序的分数。需要预测转化概率时，应单独评估概率校准。

### 8.3 训练参数

| 参数 | 作用 |
|--------|--------|
| `num_leaves` | 每棵树最多有多少叶子节点 |
| `n_estimators` | Boosting 迭代次数 |
| `learning_rate` | 每棵树的学习步长 |
| `label_gain` | 不同相关性等级对应的增益 |
| `lambdarank_truncation_level` | 训练重点关注的前排范围 |

特别是最后一个参数。

假设你主要关心 NDCG\@10，那么训练时也应该重点关注前10个位置附近的排序错误。

LightGBM 官方建议将 truncation level 设置为目标 K 略大一些，例如 K+3，具体仍需实验验证。citeturn394269search2turn394269search8

---

## 九、和 LR、DeepFM 做公平比较

用相同的候选集、查询级训练/验证/测试切分、同一时刻可用的特征和同一套标签比较。在同一查询内生成商品对，整组划给一个数据集。来自行为日志的训练数据还要按时间划分，检查是否有同一请求或特征统计跨越切点。

| 模型 | 一种训练目标 | 对比方式 |
| -------- | -------- | -------- |
| LR | 二值交叉熵 | 用同一批点击或归因转化标签训练，作为概率基线 |
| DeepFM | 二值交叉熵 | 同一行为标签下比较学习特征交互的收益 |
| LambdaMART | 基于同组标签差异与 NDCG 变化的代理梯度 | 可先用同一二值标签，随后单独对比多级相关性实验 |

主表对所有模型用同一评估标签报告 NDCG\@K、MRR、约束违例和延迟。采用行为标签时可另报 AUC、GAUC 和有效组数。训练目标或标签定义变化时另列对比，便于判断收益来自模型还是数据口径。

## Bad Case 与适用边界

我不希望你学完以后认为搜索精排就应该全部使用 LambdaMART。

它有几个明显局限：

| 局限 | 具体表现 |
|--------|--------|
| 文本理解能力有限 | 需要先通过 BM25、Embedding 等提取文本匹配特征 |
| 序列建模能力弱 | 不擅长直接建模用户长期行为序列 |
| 高维稀疏特征处理 | 通常不如专门设计的 Embedding 模型灵活 |
| 依赖特征工程 | 特征质量对模型效果影响很大 |
| 点击偏差 | 直接用点击标签训练可能学习到位置偏差 |

最后一点尤其重要。

搜索结果排在第一位，本来就更容易获得点击。

如果直接把点击当作相关性标签，模型可能会学到：

> 排在前面所以有人点击，有人点击所以应该继续排在前面。

这会形成位置偏差。

XGBoost 甚至专门实现了 Unbiased LambdaMART，通过位置偏差建模来改善点击数据训练。citeturn485454view2

这也说明，LTR 不只是一个损失函数的问题，训练样本的质量同样重要。

---

## 十一、今天最重要的知识对比

把我们今天学到的模型放在一起：

| 模型 | 范式 | 核心思想 | 学习重点 |
|--------|--------|--------|--------|
| LR | Pointwise | 独立预测分数 | 点击/转化概率 |
| RankNet | Pairwise | 比较两个商品 | 相对顺序 |
| LambdaRank | Pairwise + 指标感知 | 用 ΔNDCG 调整梯度 | 排序指标 |
| LambdaMART | LambdaRank + GBDT | 树模型学习排序梯度 | 结构化特征排序 |
| ListNet | Listwise | 学习列表概率分布 | 整体列表排序 |
| Deep Neural Ranker | 可采用多种目标 | 深度建模 Query-Item 关系 | 语义与复杂交互 |



## 随堂测试

同一个查询下，真实等级为 P1=3、P2=1、P3=0。LR 把 P1 排第一，LambdaMART 把 P2 排第一，两种结果都把 P3 放在最后。

??? question "1. NDCG@1 更高的是哪个结果？"
    理想第一名的增益是 \(2^3-1=7\)，第一名的折扣是 1。LR 给出 \(7/7=1\)，本例 LambdaMART 给出 \(1/7\approx0.143\)。这是一个验证组的结果，汇总时还要看其他查询。

??? question "2. 已有 BM25、向量相似度和类目匹配，如何判断是否需要 DeepFM？"
    在一致的候选、标签、时间切分和评估协议下比较。关注稀疏特征交互是否改善相应场景的质量，同时测延迟和资源成本，再确定是否值得引入。

## 面试问题

- 为什么 LightGBM 的 `group=[3,3]` 要求行按请求连续排列？组数错了会如何影响配对？
- 为什么把交换位置对 NDCG 的影响乘到商品对梯度上？截断位置 K 如何影响计算？

## 项目实践

在 Travel Search MVP 中保存一个请求级候选表。用固定候选比较 LR、DeepFM 和 LambdaMART。按票种、长尾查询和预算场景报告效果，并记录单请求候选数和推理延迟。用 [Day 15.5 的归因与标签口径](day-15-5.md) 写清训练集中的行为标签如何产生。

## 参考文献

- Chris J. C. Burges，2010。[From RankNet to LambdaRank to LambdaMART: An Overview](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/)。
- XGBoost。[Learning to Rank](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html)。
- LightGBM。[LGBMRanker API](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html) · [LambdaRank 参数](https://lightgbm.readthedocs.io/en/stable/Parameters.html#lambdarank_truncation_level)。
- CatBoost。[Ranking objectives and metrics](https://catboost.ai/docs/en/concepts/loss-functions-ranking)。

下一课是 [Day 15.5 · 排序监督信号与订单归因](day-15-5.md)。
