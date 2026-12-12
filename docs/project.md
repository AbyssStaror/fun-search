# Travel Search MVP

课程用一个小型旅游商品搜索项目把算法接起来。当前版本可运行词项检索、基础约束过滤和双塔候选召回。三个商品、查询和后续练习中的行为标签均为合成教学数据。

| 商品 | 城市 | 品类 | 标价（元） | 可退款 |
| --- | --- | --- | ---: | --- |
| T01 杭州西湖湖景酒店 | 杭州 | 酒店 | 680 | 是 |
| T02 杭州灵隐寺门票 | 杭州 | 门票 | 75 | 否 |
| T03 苏州太湖亲子酒店 | 苏州 | 酒店 | 520 | 是 |

[查看合成商品 JSON](assets/data/catalog.json) · [下载 Notebook](resources/travel-search.ipynb){: download="travel-search.ipynb"}

## 检索流程

```mermaid
flowchart TD
    catalog["合成商品目录"] --> index["构建倒排表"]
    catalog --> item["商品塔编码"]
    query["查询"] --> constraints["抽取城市、品类、预算等"]
    query --> lexical["切词并计算 TF-IDF 或 BM25"]
    index --> lexical
    query --> dense["查询塔编码并计算余弦"]
    item --> dense
    lexical --> filter["对所选方法的候选做过滤"]
    dense --> filter
    constraints --> filter
    filter --> result["返回 Top K"]
```

命令行每次选一种召回方法。词项库的 DF、平均长度按同一份目录计算，过滤在截断 Top K 之前执行。简化的双塔由规则生成向量，查询与商品分别编码。实体链接作为独立步骤供 Notebook 实验。

## 本地运行 { #run }

用 Python 3.12 从仓库根目录执行。示例使用标准库。

```bash
python -m examples.travel_search "西湖 酒店" --method tfidf
python -m examples.travel_search "杭州酒店 700元以内 必须可退款" --method bm25
python -m examples.travel_search "带娃住宿" --method dual --top-k 2
```

第一条应按 T01、T03 返回，第二条只有 T01，第三条的 Top 2 为 T03、T01。也可以在 [算法实验](labs.md) 中复核打分细节。

### Jupyter Notebook

在仓库根目录安装并启动 JupyterLab，然后打开 **docs/resources/travel-search.ipynb**，选择当前 Python 环境并运行全部单元格。Notebook 会读取同一份合成目录并导入项目模块。

```bash
python -m pip install jupyterlab
python -m jupyterlab
```

## 项目路线

| 阶段 | 实现内容 | 验收方式 |
| --- | --- | --- |
| Day 1–4 | 倒排索引、分词、词项打分 | 用手算核对候选和分数 |
| Day 5–6 | 查询槽位、实体消歧与约束 | 比较抽取证据、过滤原因和边界 |
| Day 7–13 | 向量、双塔、近似检索与多路融合 | 用精确 Top K 和人工标注对照 |
| Day 14–19 | 评估、特征工程、重排与个性化对照 | 复核归因和相关性，以同一批合成候选测试硬约束、多样性及无画像回退 |
| Day 20–25 | LLM 搜索阶段交接、抽槽、改写、级联和重排 | 比较意图保留、质量、延迟和成本 |
| Day 26–31 | 多轮任务、工具调用和组合搜索 | 用工具轨迹与最终约束共同验收 |
| Day 32–36 | 生成式召回、Semantic ID、RQ-VAE | 在同一评测集上和既有基线对照 |

排序阶段先以硬过滤和通用排序为基线。重排用合成商品复算，画像加权用于验证排序边界。[Day 18](course/day-18.md) · [Day 19](course/day-19.md#ranking-wrap-up)

接入 Elasticsearch 时，可用两版合成票品分别验收离线文档、Bulk 导入、别名发布和回滚。[Day 21.5 索引构建与数据工程](course/day-21-5.md)

保留原始查询、规范化结果、候选、分数和过滤原因。扩充合成评测集时记录标签口径、数据版本与失败样例，便于逐课判断哪一步带来变化。 [第一课](course/day-01.md)
