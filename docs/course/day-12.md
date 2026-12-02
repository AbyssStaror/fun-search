---
lesson:
  day: 12
  status: ready
  minutes: 12
  summary: "理解 HNSW 分层图与三个调参项，比较精确检索、IVF 和 HNSW，并读懂 Elasticsearch 的 kNN 配置。"
---

# Day 12 — HNSW：原理速览与工程选型

今天重点理解 HNSW 如何找近邻，建图和查询的参数分别控制什么，以及在 Elasticsearch 和旅行商品检索中如何选型。

## 业务问题

[Day 11](day-11.md) 的 IVF 先找到离查询最近的聚类中心，再搜索簇内商品。HNSW（Hierarchical Navigable Small World，分层可导航小世界图）把向量连成近邻图，从入口沿着图里的边移动，逐渐靠近查询。两者都能减少在线阶段要比较的向量数量。

假设用户搜索「上海迪士尼成人门票」。全站语义召回面对上百万商品，可以评估近似索引。若景区页的业务规则已经把候选缩到 50 件，直接算出这些商品的相似度通常更适合先做基线。

## 算法原理

### 分层图如何查找近邻？

- **底层 Layer 0** 包含全部商品节点，用于更细致的近邻搜索。
- **更高的层** 节点更少。搜索在稀疏层中先找到离查询更近的区域。
- 从高层入口开始，比较当前节点和邻居的距离。移动到更近的节点，直到本层没有更近的邻居，然后进入下一层。底层维持候选集合，比较多个有希望的近邻。

~~~mermaid
flowchart TD
    A[从上层入口开始] --> B[沿近邻边移动]
    B --> C[用当前最优节点进入下一层]
    C --> D[底层探索多个候选]
    D --> E[返回 Top K]
~~~

### 三个调参项

| 参数 | 生效阶段 | 主要作用 |
| --- | --- | --- |
| `M` | 建图 | 控制节点的邻居连接密度。实际连接上限可以随层和实现而变化 |
| `efConstruction` | 建图 | 控制为新节点挑选连接时考察的候选规模 |
| `efSearch` | 查询 | 控制在线需要探索的候选范围 |

提高 `M` 会给图增加连接和内存开销。提高 `efConstruction` 可能改善图的质量，也增加建图时间。索引已经建好时，可以先改变 `efSearch`，观察是否用可接受的延迟换来更高的 ANN Recall。若还有缺口，再考虑重建索引验证建图参数。

### HNSW 和 IVF 的工程取舍

| 比较项 | IVF | HNSW |
| --- | --- | --- |
| 结构 | 聚类中心与倒排列表 | 分层近邻图 |
| 查询 | 由 `nprobe` 选择要搜索的簇 | 沿图导航，用 `efSearch` 控制搜索 |
| 构建 | 聚类训练和向量分配 | 逐步选邻居和连边 |
| 存储 | IVF-Flat 保存原向量，IVF-PQ 可压缩 | 保存向量表示和图结构，可评估量化 |
| 优先测试的场景 | 关注向量压缩、内存预算与大库容量 | 内存充足、重视低延迟与高召回 |

先用同一批查询和同一批商品建立精确 Top K。然后比较 ANN Recall、P99、索引大小、构建时间和更新成本。索引比较还应对齐相似度度量、过滤条件和硬件。规模超过内存预算时，可以进一步评估量化或磁盘型索引，例如 Elasticsearch 的 DiskBBQ。

## 手算示例

100 万件商品，每个商品的向量为 1024 维 Float32，单个分量占 4 字节。按十进制单位，原始向量约占

$$
10^6\times1024\times4=4{.}096\ \mathrm{GB}.
$$

取 `M=16`，按 Elastic 文档的图结构估算方式，额外图结构约为

$$
10^6\times4\times16=64\ \mathrm{MB}.
$$

这是用于容量规划的估算。实际内存还与实现、分层、量化后的索引文件和文件缓存有关。对于单景区 50 个 128 维候选，精确点积需要 $50\times128=6400$ 次乘法。先测这条路径，再判断独立建图能否节省端到端成本。

## Python 实现

下面用五个合成商品向量、固定的分层图和平方 L2 距离演示搜索。查询从 P1 出发，在上层沿着更近的节点到达 P3。然后进入底层，把已发现的节点放进优先队列，优先展开最近节点的邻居。

~~~python
from heapq import heappop, heappush

items = {"P1": (0, 0), "P2": (4, 0), "P3": (7, 2), "P4": (8, 0), "P5": (9, 1)}
query = (10, 0)
upper = {"P1": ["P2"], "P2": ["P1", "P3"], "P3": ["P2"]}
bottom = {**upper, "P3": ["P2", "P4"], "P4": ["P3", "P5"], "P5": ["P4"]}


def distance(product_id):
    return sum((a - b) ** 2 for a, b in zip(query, items[product_id], strict=True))


entry = "P1"
while True:
    nearest = min(upper[entry], key=distance)
    if distance(nearest) >= distance(entry):
        break
    entry = nearest


def search_bottom(entry_id, expansion_budget):
    seen = {entry_id}
    frontier = [(distance(entry_id), entry_id)]
    for _ in range(expansion_budget):
        if not frontier:
            break
        _, current = heappop(frontier)
        for neighbor in bottom[current]:
            if neighbor not in seen:
                seen.add(neighbor)
                heappush(frontier, (distance(neighbor), neighbor))
    return min(seen, key=lambda product_id: (distance(product_id), product_id))


assert entry == "P3"
assert search_bottom(entry, 1) == "P4"
assert search_bottom(entry, 2) == min(items, key=distance) == "P5"
for budget in (1, 2):
    found = search_bottom(entry, budget)
    print(f"budget={budget} item={found} squared_distance={distance(found)}")
~~~

展开一次时，P4 是已发现的最近节点，平方距离为 4。继续展开 P4 后可以访问 P5，平方距离为 2，与全量精确扫描一致。这里的预算按展开节点数计算。实际库中的 `efSearch` 用来控制候选范围，具体停止条件和建图方法可参见论文与实现。

### Elasticsearch 中的向量字段和 kNN { #elasticsearch-knn }

下例以支持显式 `hnsw` 的 Elasticsearch 8.19 为示例，使用三维合成向量。商品向量、查询向量与 `dims` 都是 3。实际接入时，由同一双塔版本生成维度一致的两侧向量。

~~~text
PUT fun-search-hnsw-demo
{
  "mappings": {
    "properties": {
      "poi_id": {"type": "keyword"},
      "title": {"type": "text"},
      "embedding": {
        "type": "dense_vector",
        "dims": 3,
        "similarity": "cosine",
        "index_options": {"type": "hnsw", "m": 16, "ef_construction": 100}
      }
    }
  }
}

PUT fun-search-hnsw-demo/_doc/P1?refresh=wait_for
{
  "poi_id": "shanghai-disney",
  "title": "上海迪士尼成人票",
  "embedding": [0.12, 0.25, 0.31]
}

POST fun-search-hnsw-demo/_search
{
  "knn": {
    "field": "embedding",
    "query_vector": [0.12, 0.25, 0.31],
    "k": 1,
    "num_candidates": 20,
    "filter": {"term": {"poi_id": "shanghai-disney"}}
  },
  "_source": ["poi_id", "title"]
}
~~~

这组请求通过景区过滤后应返回 `P1`。`m` 和 `ef_construction` 用于建图，示例分别设为 16 和 100。`num_candidates` 是每个分片的近似搜索候选规模，作用类似通用算法里的 `efSearch`，两者的数值需要各自按引擎评估。索引类型、默认量化和参数支持随版本变化，部署时按对应文档配置。

## Bad Case

**召回低时同时调大三个参数。** 如果 `efSearch`、`efConstruction`、`M` 一起改变，就很难区分是在线预算变大还是图质量变化。先固定索引扫描查询预算，然后独立对比建图参数并记录构建成本。

**取全站 Top K 后才过滤景区。** 最近邻如果集中在其他 POI，过滤后候选可能不够。在已经找到少量有效商品时，可对这批商品精确打分。全站近似召回可以用 kNN 的过滤能力，并单独评估过滤选择性带来的代价。

## 随堂测试

??? question "1. 召回偏低而延迟还有余量，先改什么？"
    先固定图，增大查询预算 `efSearch`，或在 Elasticsearch 里测试较大的 `num_candidates`。确认这项变化的 Recall 和 P99 后，再决定是否重新建图。

??? question "2. 1000 万件全站商品已经筛到当前景区的 200 件，还需要建 HNSW 吗？"
    先对这 200 件精确打分。若维度是 128，每次查询仅需要 25,600 次点积乘法。若业务还需要全站语义召回，则针对全站候选单独测试带过滤的 ANN。索引范围取决于不同入口的候选集。

## 面试问题

- `M`、`efConstruction` 和 `efSearch` 分别在何时生效？如何设计一次只改变一个变量的实验？
- Elasticsearch 词法倒排、IVF 倒排表和 HNSW 图分别怎样从查询定位候选？

## 项目实践

在 [Travel Search MVP](../project.md) 保留一组固定的合成查询，保存精确检索、IVF 和 HNSW 的 Top K。分别记录召回率、延迟、内存和构建时间。再对「当前 POI 已确定」的查询加过滤，比较精确扫描小候选集与带过滤 ANN 的结果。

## 参考文献

- Yu. A. Malkov、D. A. Yashunin，2016 年预印本。[Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320)。
- Elastic。[Dense vector（8.19）](https://www.elastic.co/guide/en/elasticsearch/reference/8.19/dense-vector.html) · [kNN search](https://www.elastic.co/docs/solutions/search/vector/knn) · [Tune approximate kNN search](https://www.elastic.co/docs/deploy-manage/production-guidance/optimize-performance/approximate-knn-search)。
- Faiss。[Faiss indexes](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)。
