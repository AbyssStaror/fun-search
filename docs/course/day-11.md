---
lesson:
  day: 11
  status: ready
  minutes: 15
  summary: "用精确 Top K 评估向量索引，理解 LSH、IVF、HNSW 与召回和延迟的取舍。"
---

# Day 11 — ANN 近似最近邻检索

前几课用双塔学习商品和查询的向量表示。这一课把训练好的双塔接到召回引擎，重点看近似最近邻检索怎样缩小搜索范围，以及怎样验证它找回了多少精确近邻。

## 一、双塔训练完成后，怎么取回商品？

假设旅行商品库有 1000 万件商品，每个商品有一个 128 维 Embedding。离线用 Item Tower 编码商品并构建索引。在线输入「上海迪士尼适合亲子游玩的免排队门票」，Query Tower 生成查询向量 $q$，检索器在商品向量中找最相似的 200 个。这个问题叫 Nearest Neighbor Search（最近邻搜索）。

最简单的方法是遍历所有商品，算内积，再按分数取 Top K。

$$
s(q,p_i)=q^\top p_i.
$$

对 $N$ 个 $d$ 维商品向量，点积计算量为 $O(Nd)$。用 $N=10^7$、$d=128$ 估算，单次查询需要比较 1000 万个向量，约 12.8 亿次乘法。若每秒 100 次查询，约为每秒 1280 亿次乘法。Float32 原始向量占 $4Nd$ 字节，约 5.12 GB。这里仅计算向量本身和点积乘法。Top K、读内存、缓存和硬件并行都会影响真实延迟。

小库可以直接做精确检索，也可以用矩阵乘法批量计算。Approximate Nearest Neighbor（ANN，近似最近邻检索）通过预先建立索引减少在线候选量。评估时把同一查询在同一批向量上的精确结果保存为基线。

| 维度 | 精确最近邻 | 近似最近邻 |
| --- | --- | --- |
| 目标 | 找到度量口径下的精确 Top K | 尽量找回精确 Top K |
| 常见方案 | 全量点积或欧氏距离 | LSH、IVF、HNSW |
| 成本 | 扫描成本由规模、维度和硬件决定 | 建索引并配置搜索预算，可能漏掉部分近邻 |

## 二、LSH、IVF 和 HNSW 怎样缩小范围？

### LSH · 用哈希桶组织相似向量

Locality Sensitive Hashing（局部敏感哈希）让相似向量更有可能落入相同的桶。对角度相似度，可以用随机超平面计算哈希位。

$$
h_r(x)=
\begin{cases}
1,&r^\top x\ge 0\\
0,&r^\top x<0.
\end{cases}
$$

两条超平面给出两位编码，把空间分成四个桶。查询落入 `11` 桶时，先比较该桶的向量。恰好落在超平面两侧的近邻可能被漏掉，可以探测相邻桶或用多张哈希表增加覆盖。

### IVF · 用聚类定位候选

Inverted File Index（聚类倒排索引）把聚类中心作为索引键，倒排表存放分配到相应中心的商品。

~~~text
词法倒排   Token → Document IDs
向量 IVF  Cluster ID → Vector IDs
~~~

以平方欧氏距离为例，离线用 K-Means 得到 $n_{\mathrm{list}}$ 个聚类中心。第 $i$ 个向量 $p_i$ 进入距离最近的中心对应的倒排表。

$$
a_i=\operatorname*{arg\,min}_j\lVert p_i-c_j\rVert_2^2.
$$

查询先定位最近的 $n_{\mathrm{probe}}$ 个聚类中心，再到这些列表里比较商品向量。IVF-Flat 将簇内向量保存为原始精度。它在扫描过的候选中使用配置的度量精确打分。后面的 Faiss 示例将向量归一化，并用内积作为比较口径。

~~~mermaid
flowchart TD
    Q[查询向量] --> C[比较聚类中心]
    C --> P[选择最近的 nprobe 个簇]
    P --> S[比较所选簇的商品向量]
    S --> T[取出 Top K]
~~~

| 参数 | 含义 | 增大后的影响 |
| --- | --- | --- |
| `nlist` | 离线聚类中心的数量 | 在分布近似均匀时，列表更短，比较中心和训练索引的成本可能增加 |
| `nprobe` | 查询要探测的列表数量 | 覆盖范围更大，通常需要多比较一些商品 |

### HNSW · 沿分层近邻图导航

Hierarchical Navigable Small World（分层可导航小世界图）把商品向量组织成图。搜索先走较稀疏的上层，靠近查询所在区域，再在包含全部节点的底层维护候选集合，探索多个潜在近邻。上层帮助导航，底层搜索预算影响召回与延迟。

| 索引 | 优先探测的位置 | 主要调参 |
| --- | --- | --- |
| LSH | 查询编码对应的桶 | 哈希位数、哈希表数量 |
| IVF-Flat | 与查询接近的聚类列表 | `nlist`、`nprobe` |
| HNSW | 图上距离查询较近的邻居 | `M`、`efConstruction`、`efSearch` |

Product Quantization（PQ，乘积量化）用于压缩向量和近似计算距离，可以与 IVF 分区搭配使用。先理解分区、图导航和压缩分别改变哪一步，便于后续比较索引。

## 三、手算 IVF 计算量和 ANN Recall

### 选几个聚类，要比较多少向量？

假设 100 万商品均匀分到 1000 个簇，每个簇约 1000 件。用全量中心搜索，探测 5 个簇时总比较次数约为 $1000+5\times1000=6000$，比扫全库少 99.4%。探测 10 个簇时约为 11,000 次，少 98.9%。簇实际大小、中心索引和硬件变化都会影响耗时，比较次数可以用来解释成本变化。

### 找回了几个精确近邻？

精确 Top 5 是 `P1, P2, P3, P4, P5`，ANN Top 5 是 `P1, P2, P3, P4, P6`。对这个查询，

$$
\mathrm{ANN\ Recall@5}=\frac{\lvert R_{\rm ANN}\cap R_{\rm Exact}\rvert}{5}=\frac45=80\%.
$$

业务 Recall 的参照则是相关性标注或事先定义的业务正样本。如果双塔把儿童票放在成人票请求的相似度前列，ANN 可以准确复现向量排序，业务 Recall 仍可能低。排查时分别看精确向量 Top K、ANN Top K 和人工标注。

## 四、Python 实现 · 用 Faiss 对比精确检索和 IVF

在虚拟环境安装可选依赖 `python -m pip install faiss-cpu numpy`。使用固定随机种子的合成向量，商品和查询都做 L2 归一化，因此内积等于余弦相似度。用 `IndexFlatIP` 计算精确基线，再用 `IndexIVFFlat` 改变探测簇数。索引训练负责学习聚类中心。

~~~python
import time

import faiss
import numpy as np

rng = np.random.default_rng(42)
item_count, dimensions, top_k = 100_000, 128, 100
items = rng.normal(size=(item_count, dimensions)).astype("float32")
queries = rng.normal(size=(100, dimensions)).astype("float32")
faiss.normalize_L2(items)
faiss.normalize_L2(queries)
faiss.omp_set_num_threads(2)

exact = faiss.IndexFlatIP(dimensions)
exact.add(items)
_, exact_ids = exact.search(queries, top_k)

nlist = 256
quantizer = faiss.IndexFlatIP(dimensions)
ivf = faiss.IndexIVFFlat(quantizer, dimensions, nlist, faiss.METRIC_INNER_PRODUCT)
ivf.train(items)
ivf.add(items)

for nprobe in (1, 4, 8, 16, 32, 64, nlist):
    ivf.nprobe = nprobe
    ivf.search(queries[:10], top_k)
    start = time.perf_counter()
    _, approx_ids = ivf.search(queries, top_k)
    batch_ms = (time.perf_counter() - start) * 1000

    recalls = []
    for reference, returned in zip(exact_ids, approx_ids, strict=True):
        returned_ids = {item_id for item_id in returned if item_id >= 0}
        recalls.append(len(set(reference) & returned_ids) / top_k)
    recall = float(np.mean(recalls))
    print(f"nprobe={nprobe:3d} recall={recall:.4f} batch_ms={batch_ms:.2f}")

assert recall == 1.0  # 扫过全部聚类后，复现本例精确 Top K。
~~~

输出每种 `nprobe` 的平均 ANN Recall@100 和 100 条查询的批次用时。最后一行的 Recall 应为 1.0000。批次用时随设备变化。要估计线上 P99，需在定义好的负载下逐请求记录延迟。这里的随机向量用于验证索引行为，旅行商品的相关性需要单独标注并评估。

## 五、Bad Case · 语义相近的商品也可能违背约束

用户搜索「上海迪士尼成人门票，预算 500 元以内，必须包含入园门票」。以下价格和分数是合成数据。

| 商品 | 相似度 | 价格 | 包含入园 | 满足查询 |
| --- | ---: | ---: | --- | --- |
| 尊享快速通行套餐 | 0.96 | 899 元 | 是 | 否，超预算 |
| 单独快速通行服务 | 0.94 | 299 元 | 否 | 否，未含入园 |
| 普通成人门票 | 0.91 | 399 元 | 是 | 是 |
| 儿童门票 | 0.88 | 299 元 | 是 | 否，票种不符 |
| 成人优惠门票 | 0.85 | 359 元 | 是 | 是 |

若向量检索只取 Top 2，再过滤，结果为空。预筛选先限定符合属性约束的商品，再做向量检索。后筛选先取向量候选，再应用约束，候选不足时要扩搜或采用过滤协同的索引能力。比较这些方案时，按过滤选择性记录可用候选数与延迟。

另一个常见问题是查询模型与商品索引的版本不匹配。两代双塔即使向量维度相同，空间也可能不同。上线前用同一模型版本重新生成商品向量，复核新索引的召回指标，再一起切换查询模型和索引别名，并保留上一套可回滚配置。

## 六、随堂测试

下面是合成教学输入，用于练习延迟预算下的选型。

| 实验 | nprobe | ANN Recall@200 | P99 | 业务 Recall@200 |
| --- | ---: | ---: | ---: | ---: |
| A | 4 | 80% | 5 ms | 65% |
| B | 16 | 93% | 12 ms | 76% |
| C | 64 | 98% | 30 ms | 77% |
| D | 128 | 99.5% | 55 ms | 77.2% |

??? question "1. P99 预算为 20 ms，选哪组？"
    A 和 B 都满足预算，B 的业务 Recall 为 76%，高于 A 的 65%。在这组输入下选 B。C 和 D 超出了延迟预算。

??? question "2. 为什么 B 到 D 的业务 Recall 变化更小？"
    ANN Recall 增加 6.5 个百分点，业务 Recall 只增加 1.2 个百分点。先看精确向量 Top K 能找回多少标注商品。若精确检索的业务 Recall 也偏低，下一步应检查向量模型、负样本训练、过滤条件和遗漏的召回通道。

## 面试问题

- 一个景区只有 50 件已知候选时，如何比较精确打分与建立 ANN 索引的成本？哪些指标会改变你的选择？
- 为什么两代 Item Tower 的输出维度都是 128，仍需要核对查询模型和向量索引的兼容性？

## 项目实践

先在 [Travel Search MVP](../project.md) 上固定查询、商品向量和 Top K。保存精确近邻与每次修改 `nprobe` 后的候选，再加入预算和票种标签，对比 ANN Recall、业务 Recall 与实际可用结果数。分别记录查询层延迟与过滤后候选不足的比例。

## 参考文献

- Faiss。[Faiss indexes](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) · [MetricType and distances](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)。
- Moses S. Charikar，2002。[Similarity Estimation Techniques from Rounding Algorithms](https://www.cs.princeton.edu/courses/archive/spring04/cos598B/bib/CharikarEstim.pdf)。
- Yu. A. Malkov、D. A. Yashunin，2016 年预印本。[Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320)。

下一课是 [Day 12 · HNSW](day-12.md)，将展开图构建、搜索队列和参数调优。
