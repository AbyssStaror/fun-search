---
chat_markdown: true
lesson:
  day: 9
  status: ready
  minutes: 15
  summary: 讲解双塔训练样本、BCE、BPR、InfoNCE 与批内负样本。
---

# Day 9：双塔模型的训练样本与 Loss

**第三阶段：现代召回算法** Day 9 · 预计15分钟

Embedding ✓ → 双塔架构 ✓ → 训练与 Loss → 负采样 → ANN → HNSW → RRF

哈哈哈哈，原来你和副 mentor 还是同一本教材的读者。

既然你之前已经看过《互联网大厂推荐算法实战》，那接下来我会适当减少基础概念的介绍，更多地从**工业界的样本构造、训练机制、算法选型以及线上落地**出发。

另外，上一课你填写的六道双塔特征归属题全部正确，说明架构部分已经掌握了。

今天的重点是：假设携程真的让你从零负责一个模型召回模块，你应该怎么造样本、选择 Loss，以及训练出一个真正能够用于向量检索的双塔模型？

## 一、召回模型和精排模型的训练目标有什么不同？

你在携程训练 LR 和 DeepFM 时，使用的是曝光日志与订单归因构造的样本。

假设某次请求产生了以下曝光：

| trace\_id | uid | product\_id | order\_label |
|--------|--------|--------|--------|
| T001 | U01 | P1 | 0 |
| T001 | U01 | P2 | 1 |
| T001 | U01 | P3 | 0 |
| T001 | U01 | P4 | 0 |

精排模型需要预测每个商品产生订单的概率。

\[
p_i=P(Order=1\mid u,i,c)
\]

然后根据概率进行排序。

但是召回模型面对的是一个更大的候选空间。

```svg
<svg viewBox="0 0 340 255" width="100%" xmlns="http://www.w3.org/2000/svg"><path d="M12 16 H328 L285 69 H55 Z" fill="#5487cf" fill-opacity=".18" stroke="#5487cf" stroke-opacity=".6" /><text x="170" y="36" font-size="13" font-weight="600" text-anchor="middle" fill="currentColor">全量商品库</text><text x="170" y="54" font-size="11" text-anchor="middle" fill="currentColor">1,000,000 件</text><path d="M170 69 V89" stroke="currentColor" stroke-opacity=".4" /><path d="M58 89 H282 L248 142 H92 Z" fill="#5487cf" fill-opacity=".28" stroke="#5487cf" stroke-opacity=".6" /><text x="170" y="110" font-size="13" font-weight="600" text-anchor="middle" fill="currentColor">双塔召回</text><text x="170" y="128" font-size="11" text-anchor="middle" fill="currentColor">500 件候选</text><path d="M170 142 V160" stroke="currentColor" stroke-opacity=".4" /><path d="M95 160 H245 L216 210 H124 Z" fill="#0d9488" fill-opacity=".22" stroke="#0d9488" stroke-opacity=".7" /><text x="170" y="181" font-size="13" font-weight="600" text-anchor="middle" fill="currentColor">精排与重排</text><text x="170" y="198" font-size="11" text-anchor="middle" fill="currentColor">Top 10</text><path d="M170 210 V228" stroke="currentColor" stroke-opacity=".4" /><text x="170" y="245" font-size="12" text-anchor="middle" fill="currentColor">最终曝光</text></svg>
```

示例规模，并非携程实际生产参数。

| 维度 | 召回 | 精排 |
|--------|--------|--------|
| 候选空间 | 海量商品 | 已召回的候选集 |
| 主要任务 | 尽量找全相关商品 | 将优质商品排在前面 |
| 特征交互 | 受独立编码限制 | 可以充分交叉 |
| 常用 Loss | BCE、BPR、Softmax、InfoNCE | BCE、Pairwise、Listwise |
| 常用评估 | Recall\@K、HitRate\@K | AUC、GAUC、NDCG |
| 犯错的后果 | 相关商品可能永远无法进入精排 | 相关商品可能排名靠后 |

**召回是精排的上限之一。** 如果用户真正想买的商品没有被召回，后面的精排模型再强也无济于事。

这就是为什么召回模型特别强调正负样本之间的相对匹配关系。

## 二、双塔模型的训练样本是如何构造的？

这部分你应该会非常熟悉，因为它和你之前在携程构造训练样本有直接联系。

### 2.1 搜索场景的正样本

假设我们有一张搜索行为日志表：

| trace\_id | Query | product\_id | click | order |
|--------|--------|--------|--------|--------|
| T001 | 迪士尼免排队门票 | P1 普通门票 | 1 | 0 |
| T001 | 迪士尼免排队门票 | P2 快速通行套餐 | 1 | 1 |
| T001 | 迪士尼免排队门票 | P3 儿童门票 | 0 | 0 |
| T002 | 上海亲子酒店 | P4 亲子酒店 | 1 | 1 |
| T002 | 上海亲子酒店 | P5 商务酒店 | 0 | 0 |

如果我们以订单作为正样本的监督信号，那么可以提取：

```text
(Query 1, P2)
(Query 2, P4)
```

如果我们以点击作为监督信号，则可以提取：

```text
(Query 1, P1)
(Query 1, P2)
(Query 2, P4)
```

两种方法有什么区别？

| 正样本来源 | 优点 | 缺点 |
|--------|--------|--------|
| 点击 | 数据丰富 | 可能存在标题吸引、误点等噪声 |
| 下单 | 商业意图明确 | 正样本稀疏，受到价格等因素影响 |
| 人工相关性标注 | 直接监督语义相关性 | 标注成本高 |
| LLM 相关性标注 | 容易扩充数据规模 | 存在标注偏差，需要独立验证 |

搜索相关性和商业转化并不是完全等价的。

例如用户搜索迪士尼快速通行门票，找到了完全符合要求的商品，但是因为价格太贵没有购买。

对于搜索相关性任务，它仍然可以是一个正样本；对于订单转化任务，它却是一个未转化样本。

所以，在训练召回模型之前，首先要明确：**我们希望模型召回语义相关的商品，还是更有可能产生转化的商品？**

不同召回通道甚至可以采用不同的监督信号。

### 2.2 推荐场景的正样本

如果是你之前的携程货架推荐，没有 Query，那么训练数据可以设计为：

```text
(User, Context, Positive_Item)
```

例如：

| uid | 当前 POI | 用户人群 | 正样本商品 |
|--------|--------|--------|--------|
| U01 | 上海迪士尼 | 亲子 | 家庭套票 |
| U02 | 上海迪士尼 | 情侣 | 双人票 |
| U03 | 北京环球影城 | 成人 | 快速通行套餐 |

左塔输入 User + Context，右塔输入 Item。

数学形式与搜索双塔并没有本质区别。

### 2.3 负样本从哪里来？

这是召回训练真正复杂的地方。

假设 U01 在上海迪士尼购买了家庭套票。

我们可以构造不同类型的负样本：

**当前请求**

U01 · 上海迪士尼 · 亲子出行

**正样本**

迪士尼家庭套票

已下单

---

**随机负样本**

北京某商务酒店

容易区分

**曝光负样本**

迪士尼普通成人票

曝光未购买

**困难负样本**

名称相似但不满足家庭需求的套餐

难以区分

随机负样本很容易被模型识别，但训练价值可能比较有限。

困难负样本（Hard Negative）更接近模型真正容易犯错的情况，通常值得重点关注。

不过，曝光未购买不代表用户不喜欢，语义相似的商品也不一定是真正的负样本。

这就是下一课要深入讲的 False Negative 问题。

---

## 三、为什么不能只用正样本训练双塔？

假设双塔输出两个向量：

\[
\mathbf q=f_\theta(Query)
\]

\[
\mathbf v=g_\phi(Item)
\]

使用余弦相似度作为匹配得分。

如果我们只希望正样本相似度尽可能大，那么可以设计：

\[
\mathcal L=1-\cos(\mathbf q,\mathbf v^+)
\]

看起来似乎很合理。

但是模型可能学到一种退化解：**所有 Query 和所有 Item 都输出完全相同的向量。**

**仅拉近正样本的退化解**

正样本相似度很高，但无法区分商品。

**引入正负样本对比**

相关对象聚集，不相关对象相互区分。

Embedding Collapse（表示坍塌）示意，不是真实模型降维结果。

这时候每一对正样本的余弦相似度都是 1，Loss 可以达到 0。

但是召回模型完全丧失了区分能力。

因此，在这种简单的训练目标下，我们必须引入负样本或者其他防止表示坍塌的机制，让模型不仅学习什么是相关，还要学习什么是不相关。

这就是 Contrastive Learning（对比学习）的基本思想。

## 四、双塔模型的三种常见 Loss

这部分是今天的核心。

### 4.1 BCE Loss：Pointwise

这是你最熟悉的 Loss。

首先计算双塔的点积：

\[
s_i=\mathbf q^\top\mathbf v_i
\]

然后经过 Sigmoid：

\[
p_i=\sigma(s_i)
\]

最后计算二元交叉熵：

\[
\mathcal L_{\mathrm{BCE}}
=-\frac1N\sum_{i=1}^{N}
[y_i\log p_i+(1-y_i)\log(1-p_i)]
\]

训练样本形式：

| Query | Item | Label |
|--------|--------|--------|
| 迪士尼快速通行 | 快速通行套餐 | 1 |
| 迪士尼快速通行 | 普通成人票 | 0 |
| 迪士尼快速通行 | 北京酒店 | 0 |

这种方法可以直接复用你之前熟悉的样本构造方式。

每个 Query-Item Pair 都被单独判断为正样本或负样本。

**BCE 不会显式地在 Loss 中比较同一个 Query 下两个商品的得分差距，但仍然可以通过训练学习出排序能力。**

此外，如果双塔输出经过 L2 归一化，点积被限制在 \[-1, 1\]，通常还需要考虑 Logit Scale 等设计，不能简单假设 Sigmoid 输出就是可靠的真实 CVR。

### 4.2 BPR Loss：Pairwise

BPR 全称 Bayesian Personalized Ranking。

它关注的不是某个商品的绝对预测概率，而是正样本能不能排在负样本前面。

训练样本形式变成三元组：

\[
(q,i^+,i^-)
\]

损失函数为：

\[
\mathcal L_{\mathrm{BPR}}
=-\log\sigma(s^+-s^-)
\]

假设用户购买了快速通行套餐，没有购买普通门票。

模型输出：

\[
s^+=2,\quad s^-=1
\]

那么：

\[
\mathcal L=-\log\sigma(1)
\approx0.313
\]

如果模型错误地把负样本排在前面：

\[
s^+=1,\quad s^-=2
\]

那么 Loss 就变成约 1.313。

genui{"charts_widget_v2":{"content":{"chartType":"line","xKey":"delta","xAxisLabel":"\u6b63\u6837\u672c\u5f97\u5206 \u2212 \u8d1f\u6837\u672c\u5f97\u5206","series":[{"dataKey":"loss","label":"BPR Loss"}],"data":[{"delta":-4,"loss":4.018},{"delta":-3,"loss":3.049},{"delta":-2,"loss":2.127},{"delta":-1,"loss":1.313},{"delta":0,"loss":0.693},{"delta":1,"loss":0.313},{"delta":2,"loss":0.127},{"delta":3,"loss":0.049},{"delta":4,"loss":0.018}]}}}

正样本和负样本的得分差距越大，Loss 越小。

这其实就是你之前考虑在携程精排实验中尝试 Pairwise Loss 的基本思路。

区别在于，现在我们将它应用到召回阶段的 Embedding 学习。

### 4.3 InfoNCE Loss：对比学习（重点）

假设一个 Query 有一个正样本和多个负样本。

例如：

```text
Query：迪士尼免排队门票

正样本：快速通行套餐
负样本1：普通成人票
负样本2：北京环球影城门票
负样本3：上海商务酒店
```

InfoNCE 的单样本损失可以写成：

\[
\mathcal L_i=
-\log
\frac{\exp(s(q_i,d_i^+)/\tau)}
{\exp(s(q_i,d_i^+)/\tau)+
\sum_{j=1}^{K}\exp(s(q_i,d_j^-)/\tau)}
\]

其中：

- \(s(q,d)\)：Query 和 Item 的相似度；
- \(d_i^+\)：正样本；
- \(d_j^-\)：负样本；
- \(\tau\)：Temperature，温度参数。

你应该能看出来，**这其实就是在候选商品维度上做 Softmax，然后计算交叉熵。**

模型需要从一组候选商品中识别出正确的正样本。

---

## 五、完整手算一次 InfoNCE Loss

假设 Query 为「上海迪士尼免排队门票」。

双塔给出以下未经归一化的匹配 Logit，暂时令温度为 1。

| 商品 | 样本类型 | Score |
|--------|--------|--------|
| P1 快速通行套餐 | 正样本 | 2 |
| P2 普通成人票 | 负样本 | 1 |
| P3 上海酒店 | 负样本 | 0 |

第一步，计算指数：

\[
e^2=7.389,\quad e^1=2.718,\quad e^0=1
\]

第二步，计算正样本的 Softmax 概率：

\[
P(P_1\mid q)=
\frac{7.389}{7.389+2.718+1}
\approx0.665
\]

第三步，计算 Loss：

\[
\mathcal L=-\ln(0.665)
\approx0.408
\]

**Softmax 概率分布**

---

当前 InfoNCE Loss

# 0.408

如果训练之后，正样本的得分越来越高，负样本的得分越来越低，那么正样本的 Softmax 概率就会趋近于 1，Loss 也会趋近于 0。

注意，这里的 Softmax 概率是**在当前候选样本集合中选择正样本的相对概率**，并不是商品的真实下单概率。

这一点和你之前训练 CVR 模型时的概率含义不同。

## 六、Temperature 到底起什么作用？

这是对比学习中非常重要的超参数。

\[
P_i=
\frac{\exp(s_i/\tau)}
{\sum_j\exp(s_j/\tau)}
\]

温度越低，Softmax 分布越尖锐，模型对相似度差异越敏感。

下面你可以自己调整一下。

## InfoNCE Loss 交互实验

假设一个正样本、一个困难负样本、一个简单负样本，使用余弦相似度。

正样本相似度

> **滑块**
>
> 当前值不可用。
>
> **范围：** -1 至 1
>
> **步长：** 0.05

困难负样本相似度

> **滑块**
>
> 当前值不可用。
>
> **范围：** -1 至 1
>
> **步长：** 0.05

温度 τ

> **滑块**
>
> 当前值不可用。
>
> **范围：** 0.05 至 1
>
> **步长：** 0.05

---

---

正样本概率

# %

InfoNCE Loss

[恢复默认参数]

从数学角度看，InfoNCE 对某个负样本相似度的梯度为：

\[
\frac{\partial\mathcal L}{\partial s_j}
=\frac{p_j}{\tau}
\]

而正样本的梯度为：

\[
\frac{\partial\mathcal L}{\partial s_+}
=\frac{p_+-1}{\tau}
\]

这里有一个很重要的结论：

**相似度越高的负样本，通常获得越大的梯度，模型会更加关注那些容易被错误召回的商品。**

这也是对比学习与困难负样本挖掘能够很好结合的原因。

但温度不是越低越好。如果存在错误标注或者 False Negative，过低的温度可能放大错误监督的影响。

## 七、BCE、BPR、InfoNCE 三者到底有什么不同？

**Pointwise：BCE**

逐个判断每个商品是否为正样本。

---

**Pairwise：BPR**

```svg
<svg viewBox="0 0 340 105" width="100%" xmlns="http://www.w3.org/2000/svg"><rect x="30" y="5" width="125" height="30" rx="5" fill="#0d9488" fill-opacity=".15" /><rect x="185" y="5" width="125" height="30" rx="5" fill="#d97706" fill-opacity=".15" /><text x="92" y="24" font-size="11" text-anchor="middle" fill="currentColor">正样本得分 s+</text><text x="247" y="24" font-size="11" text-anchor="middle" fill="currentColor">负样本得分 s−</text><path d="M92 35 V46 H247 V35 M170 46 V58" fill="none" stroke="currentColor" stroke-opacity=".4" /><rect x="80" y="58" width="180" height="30" rx="5" fill="#5487cf" fill-opacity=".12" /><text x="170" y="77" font-size="12" text-anchor="middle" fill="currentColor">最大化得分差距 s+ − s−</text></svg>
```

每次比较一个正样本与一个负样本。

---

**InfoNCE：候选集对比**

让一个正样本与多个负样本同时竞争。

| 维度 | BCE | BPR | InfoNCE |
|--------|--------|--------|--------|
| 样本形式 | 二元组 + Label | 正负样本三元组 | 正样本 + 多个负样本 |
| 优化对象 | 单个样本预测 | 正负得分差 | 候选集相对概率 |
| 样本间竞争 | 不显式竞争 | 两两竞争 | 多样本竞争 |
| 适合批内负采样 | 可以设计 | 可以设计 | 非常自然 |
| 温度参数 | 非必需 | 非必需 | 常用 |

如果你在 Travel Search MVP 中训练第一版双塔，我建议使用 InfoNCE 作为主要实验方案，同时将 BCE 作为对照基线。

不是因为 InfoNCE 一定更好，而是它非常适合接下来要学习的批内负采样机制。

## 八、In-batch Negative：一个 Batch 如何产生大量训练信号？

这个部分今天先讲原理，明天专门讲负采样策略。

假设 Batch Size = 4，我们有四对正样本：

| Query | 正样本 |
|--------|--------|
| Q1 迪士尼快速通行 | P1 快速通行套餐 |
| Q2 上海亲子酒店 | P2 亲子酒店 |
| Q3 环球影城门票 | P3 环球影城成人票 |
| Q4 南京博物馆讲解 | P4 博物馆导览 |

经过双塔分别编码之后：

\[
Q\in\mathbb R^{4\times128}
\]

\[
V\in\mathbb R^{4\times128}
\]

直接进行矩阵乘法：

\[
S=QV^\top\in\mathbb R^{4\times4}
\]

就可以得到所有 Query 与 Item 之间的匹配得分。

## Batch 内相似度矩阵

对角线：正样本

非对角线：假设负样本

选择需要分析的 Query

- Q1
- Q2
- Q3
- Q4
当前所选项不可用。

Temperature

> **滑块**
>
> 当前值不可用。
>
> **范围：** 0.05 至 1
>
> **步长：** 0.05

---

当前 Query 的 InfoNCE Loss

示例向量相似度为人工设定。非对角线商品不一定是真实负样本。

假设我们仅使用 Batch 内的其他商品作为负样本：

- Q1 的正样本是 P1，负样本是 P2、P3、P4。
- Q2 的正样本是 P2，负样本是 P1、P3、P4。
- 其他 Query 同理。

这样，我们原本只有四对正样本，现在却获得了 4 个正样本匹配关系和 12 个假设的负样本匹配关系。

如果 Batch Size = 256：

正样本匹配关系

# 256

批内负样本匹配关系

# 65,280

相似度矩阵形状

# 256 × 256

每个 Query 的负样本数

# 255

而且我们不需要将 65,280 个负样本 Pair 全部单独写入训练样本表。

只需要在训练阶段，通过矩阵乘法计算出来即可。

**这就是双塔独立编码在训练阶段带来的另一个巨大优势。**

## 九、PyTorch 实现：其实只需要几行代码

接着昨天的 TwoTower 模型。

我们昨天定义的 `user_tower` 和 `item_tower` 已经可以分别产生归一化后的向量。

现在训练时这样写：

```python
import torch
import torch.nn.functional as F

def contrastive_loss(
    model,
    query_features,
    item_features,
    temperature=0.07
):
    # 两侧独立编码
    q = model.user_tower(query_features)
    v = model.item_tower(item_features)

    # q.shape = [batch_size, embedding_dim]
    # v.shape = [batch_size, embedding_dim]

    # 构建 Batch 内的相似度矩阵
    logits = q @ v.T / temperature

    # 对角线对应正样本
    labels = torch.arange(
        q.size(0),
        device=q.device
    )

    loss = F.cross_entropy(logits, labels)

    return loss
```

这里最关键的是两行：

```python
logits = q @ v.T / temperature
labels = torch.arange(q.size(0))
```

假设 Batch Size = 4，那么 `labels` 就是：

```python
tensor([0, 1, 2, 3])
```

你可能会觉得奇怪，怎么这里 Label 不再是 0 和 1 了？

因为 PyTorch 的 `CrossEntropyLoss` 接收的是每一行对应的正确类别下标。

| Query | 正确商品所在列 | Label |
|--------|--------|--------|
| Q1 | 第0列 | 0 |
| Q2 | 第1列 | 1 |
| Q3 | 第2列 | 2 |
| Q4 | 第3列 | 3 |

模型的任务就是对每一行进行一次分类。

训练过程仍然是你熟悉的：

```python
optimizer.zero_grad()

loss = contrastive_loss(
    model,
    query_features,
    item_features
)

loss.backward()
optimizer.step()
```

是不是发现双塔模型的代码本身其实并不复杂？

**相比你之前训练 DeepFM，真正需要改变的不是整个训练框架，而是样本组织方式、打分方式和 Loss。**

上述实现假设每行只有一个正样本，并且 Batch 中其他商品都可以作为负样本。如果存在重复商品或多个正确商品，则需要增加 Mask 或多正样本 Loss。

---

## 十、回到你之前在携程的训练样本构造

这部分我特意拿出来讲一下。

你之前的精排样本大致是：

```sql
SELECT
    uid,
    poi_id,
    product_id,
    user_features,
    product_features,
    cross_features,
    order_label
FROM exposure_training_samples
```

使用 BCE 训练 CVR 模型。

如果要训练采用 In-batch Negative 的订单目标双塔，那么最简单的一版训练底表可以变成：

```sql
SELECT
    trace_id,
    uid,
    poi_id,
    product_id,
    user_features,
    product_features
FROM exposure_training_samples
WHERE order_label = 1
```

这里只保留正样本。

然后在 DataLoader 读取一个 Batch 时，自动利用其他样本中的商品构造批内负样本。

**携程精排样本构造**

曝光日志 JOIN 订单归因

正负样本 + User-Item 交叉特征

LR / DeepFM + BCE

---

**双塔召回样本构造（假设方案）**

曝光日志 JOIN 订单归因

提取正样本 User-Context-Item

Batch 内构造负样本与相似度矩阵

Two-Tower + InfoNCE

原来的离线用户特征表、商品特征表、订单归因机制和时间穿越防护，其实都可以继续复用。

但是你需要额外关注：

- 正样本是否受到历史推荐策略的曝光偏差影响；
- Batch 内其他商品是否真的是负样本；
- 热门商品是否在训练中被过度采样；
- 离线训练使用的商品向量是否与线上索引版本一致。

这几个问题才是真正决定模型召回质量的地方。

## 十一、如何落地到 Travel Search MVP？

结合你目前缺少真实搜索交互日志的情况，可以先使用人工构造或模型辅助标注的 Query-Item 相关性数据。

例如：

```json
{
    "query": "上海迪士尼免排队成人门票",
    "positive": {
        "product_id": "P001",
        "title": "上海迪士尼成人快速通行套餐"
    },
    "negatives": [
        {
            "product_id": "P002",
            "title": "上海迪士尼普通成人门票"
        },
        {
            "product_id": "P003",
            "title": "北京环球影城快速通行套餐"
        }
    ]
}
```

这里假设商品的实际权益已经得到标注确认，不能仅根据标题自动确定正负样本。

未来可以做以下对照实验：

| 实验 | 召回模型 | 训练目标 |
|--------|--------|--------|
| A | BM25 | 无监督训练 |
| B | 预训练文本 Encoder | 不进行领域微调 |
| C | 微调双塔 | BCE |
| D | 微调双塔 | InfoNCE |
| E | 微调双塔 | InfoNCE + Hard Negative |

使用独立测试集评估 Recall\@K、MRR、NDCG 和硬约束满足率。

这套实验设计可以研究领域微调、训练目标以及负采样策略分别带来了什么收益。

不过合成数据只能支持离线相关性实验，不能证明真实用户 CTR、CVR 或 GMV 得到了提升。

---

## 十二、今日思考题（重点）

这次我给你出三道偏业务和工程的题，而不是简单的公式计算。

### 问题一：Batch 内的 False Negative

假设一个 Batch 有以下三对正样本：

| Query | 正样本商品 |
|--------|--------|
| Q1 上海迪士尼成人门票 | P1 迪士尼成人一日票 |
| Q2 上海迪士尼一日游门票 | P2 迪士尼成人标准票 |
| Q3 北京环球影城门票 | P3 环球影城成人票 |

按照 In-batch Negative 的训练逻辑：

P2 会被当作 Q1 的负样本，P1 也会被当作 Q2 的负样本。

但是 P1 和 P2 很可能都符合两个 Query 的搜索需求。

**这种训练方式会给 Embedding 空间带来什么问题？你准备如何修改 Loss 或样本构造？**

### 问题二：曝光负样本与随机负样本

假设你在携程重新训练一个跨 POI 的推荐召回模型，可以选择两种负样本方案：

| 方案 | 负样本来源 |
|--------|--------|
| A | 用户曝光但未购买的商品 |
| B | 从全量商品库随机采样商品 |

如果每种方案都按照 1:10 的正负样本比例训练，你认为它们分别会学到什么？

是否有必要将两种负样本混合使用？

### 问题三：流行度偏差（进阶）

假设上海迪士尼成人票是整个平台最热门的商品。

因为它的订单数量非常大，所以几乎每个 Batch 中都会出现这个商品。

那么在 In-batch Negative 训练中，这个商品不仅经常作为正样本出现，也会经常作为其他 Query 的负样本出现。

**你觉得这种非均匀的采样分布，会不会影响模型最终学习到的匹配分数？**

这道题会引出下一课的 LogQ Correction。

---

## 下一课 Day 10：负样本采样策略（Negative Sampling）

我认为 Day 10 甚至比双塔架构本身更加重要。

因为你已经有相当丰富的精排样本构造经验，现在真正需要补齐的是召回阶段的采样分布、训练目标与线上检索目标之间的关系。

**双塔的网络结构可能几十行代码就能实现，但如何选择训练样本，才是召回算法工程师真正需要深入研究的地方。**

继续冲！🫡