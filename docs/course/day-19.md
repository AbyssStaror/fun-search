---
lesson:
  day: 19
  status: ready
  minutes: 11
  summary: "在同一批商品上对照通用排序和偏好加权，验证强意图、兴趣冲突与无历史时的表现。"
---

# Day 19 · 个性化搜索

## 业务问题

同搜「上海迪士尼门票」，经常亲子出行的人可能更喜欢套票。下一次他明确搜「成人单人票」，当前需求就变了。个性化搜索（Personalized Search）用用户历史或显式偏好调整搜索结果，可以帮助区分同样符合当前需求的商品。当前 MVP 没有真实用户行为，适合用合成画像验证排序逻辑和回退。

## 当前意图如何控制偏好权重

在 [Day 16](day-16.md) 的 Query × Item 相关性之上，可以加入三类关系。

| 特征 | 例子 |
| --- | --- |
| User × Item | 用户常选亲子商品，这张票支持亲子同游 |
| User × Query | 搜索「环球影城」没带城市，最近会话提过北京，可作为消歧线索 |
| User × Query × Item | 亲子偏好主要在乐园出游场景起作用，换成成人单人票就少用历史偏好 |

这样的偏好只能在当前请求允许的范围内起作用。先执行明确的 POI、价格、票种等硬条件，再对合格候选使用以下加权分。$r_i$ 是通用相关性，$u_i$ 是当前场景下的用户偏好，两者在示例中都取 $[0,1]$。

$$
s_i=(1-\alpha)r_i+\alpha u_i.
$$

权重 $\alpha$ 按请求设定。宽泛查询且画像可用时，可以尝试较大的权重。明确票种时减小权重，无可用画像时令 $\alpha=0$。下面的 0.20 和 0.03 只用于演示。如果今后从行为估计偏好，近期行为可获得较高权重，且特征只读取请求发生前可用的事件。

## 手算三个请求

三个商品均属于上海迪士尼。画像和打分均为合成值。套票含成人与儿童权益，在本例里不属于单人票。

| 商品 | 票种 | 基准相关性 $r_i$ | 亲子画像偏好 $u_i$ |
| --- | --- | ---: | ---: |
| A 成人普通票 | 成人单人 | 0.98 | 0.30 |
| B 亲子套票 | 亲子套票 | 0.92 | 0.95 |
| C 成人快速通行票 | 成人单人 | 0.90 | 0.10 |

1. **兴趣一致**。「上海迪士尼门票」允许三种票。取 $\alpha=0.20$，A 得 $0.8\times0.98+0.2\times0.30=0.844$，B 得 0.926，C 得 0.740。B 从第二升到第一。
2. **兴趣冲突**。「上海迪士尼成人单人票」先过滤 B，再用 $\alpha=0.03$ 对 A、C 打分，得到 0.960 和 0.876。为了隔离变量，例子固定了剩余商品的相关性分。实际服务会对新 Query 重新打分。
3. **无历史**。同样搜「上海迪士尼门票」，画像缺失时 $\alpha=0$，返回通用排序 A、B、C。

## Python 实现

可以直接运行。按分数降序排列，同分按商品 ID，展示保留三位小数。

~~~python
candidates = [
    ("A", "成人单人", 0.98),
    ("B", "亲子套票", 0.92),
    ("C", "成人单人", 0.90),
]
family = {"A": 0.30, "B": 0.95, "C": 0.10}


def rank(profile, required_ticket=None):
    weight = (0.03 if required_ticket else 0.20) if profile else 0.0
    scores = []
    for product, ticket, relevance in candidates:
        if required_ticket and ticket != required_ticket:
            continue
        preference = profile.get(product, relevance) if profile else relevance
        scores.append((product, (1 - weight) * relevance + weight * preference))
    return sorted(scores, key=lambda row: (-row[1], row[0]))


cases = [
    ("亲子画像", rank(family), ["B", "A", "C"]),
    ("明确成人单人票", rank(family, "成人单人"), ["A", "C"]),
    ("无画像", rank(None), ["A", "B", "C"]),
]
for label, scores, expected in cases:
    assert [product for product, _ in scores] == expected
    print(label, [(product, f"{score:.3f}") for product, score in scores])
assert f"{cases[0][1][0][1]:.3f}" == "0.926"
assert rank(None) == [(product, relevance) for product, _, relevance in candidates]
~~~

## Bad Case

- 用户月底替朋友订成人票，历史亲子订单再多也不能放宽单人票限制。用冲突请求检查硬约束是否先执行。
- 过去一次亲子浏览可能已经过时。画像生疏或与当前查询缺乏关联时降低权重，并保留通用排序。
- 训练时若用请求后的点击或订单构造画像，会把未来反馈当作当时已知的偏好。要按请求时间回放画像。

## 随堂测试

??? question "有亲子画像时，宽泛查询的第一位为什么是 B？"
    B 的混合分为 $0.8\times0.92+0.2\times0.95=0.926$，高于 A 的 0.844。显式要求成人单人票时，B 在算混合分之前就已出局。

??? question "两位用户的 Top 3 不同，能说明个性化提高满意度吗？"
    结果差异只能说明策略改变了排序。判断满意度需要带用户需求的相关性标签或真实反馈，再按新用户、明确查询、探索查询等场景比较。

## 面试问题

- 查询意图越明确，为什么通常要降低历史偏好的权重？
- 如何按请求做时间切分，避免当前点击或未来订单泄漏到用户画像？

## 项目实践

保留通用候选和通用排序作对照，用同一候选池、相同过滤条件和 K 跑三种请求。检查兴趣一致时目标商品的位置、冲突时的违规数，以及无画像时的列表是否与基线完全一致。合成画像足以检查这些规则。学习点击兴趣的 DIN、按用户改写召回向量等方法，需要足量的历史序列、搜索曝光及可归因的反馈，再按请求分组和时间切分做评估。

## 排序阶段收尾 { #ranking-wrap-up }

给当前 MVP 保留一套可回放的验收用例。用 [Day 14](day-14.md) 的相关性标签和指标核对排序，用 [Day 15.5](day-15-5.md) 的归因与时间窗口约束行为特征。需要对比学习型排序时，继续保留按相同候选、标签和请求切分评估的 LR 与 DeepFM 基线。当前优先完成 [Day 18](day-18.md) 的约束与多样性检查，个性化保留为合成对照。排序阶段在本课结束，下一阶段复用同一批查询与基线，检查 LLM 对实体和约束的处理。[下一阶段](day-20.md)

## 参考文献

- Paul N. Bennett 等，SIGIR 2012，研究短期会话和长期历史行为在搜索个性化中的作用。[Modeling the Impact of Short- and Long-Term Behavior on Search Personalization](https://www.microsoft.com/en-us/research/publication/modeling-the-impact-of-short-and-long-term-behavior-on-search-personalization/)
