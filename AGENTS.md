# Fun-Search 维护指南

## 课程编写

- 用中文行文，第一次出现英文算法名时说明它负责的搜索环节。每课预计阅读 10–15 分钟，读者可以用手算和小例子随读随核对。
- 每课依次写业务问题、算法原理与公式、手算示例、Python 实现、Bad Case、随堂测试、面试问题、项目实践和参考文献。测验用 `??? question` 折叠，每题给计算过程或判断依据。
- 以旅游商品搜索为主线。解释术语时关联候选、特征、曝光、订单归因和实际业务取舍。后续对比排序模型时保留 LR 和 DeepFM 基线，并把训练数据划分与标签定义写清楚。
- 使用合成商品、查询、曝光与订单。教学结果由提供的代码和数据可复算。对比词项、向量、混合或生成式方法时，对齐候选规模、数据、分组和评估口径，记录分场景效果、成本与失败案例。
- 引用可打开的原始论文、教材或官方文档，核对作者、标题、年份和结论。示例带上公式口径、舍入规则、查询和期望输出。
- 使用 `$...$` 和 `$$...$$` 编写 TeX。用 `mermaid` 围栏编写流程图，并在文字中说明关键步骤。站内 Markdown 链接使用相对源文件路径和稳定锚点。
- 用户指定逐字导入聊天 Markdown 时，将原文直接放在 YAML 元数据之后。`chat_markdown: true` 让构建过程适配原文里的 SVG、图表和标题。`supplement_of` 指向正课 Day 编号，导航中补充课紧跟对应正课。
- 聊天导出的交互占位符通过 `chat_labs` 在构建时挂载 `overrides/partials/` 中的网页组件。保留源 Markdown，在浏览器测试中切换选项并核对输出。

## 目录结构

| 路径 | 用途 |
| --- | --- |
| `mkdocs.yml` | Material 配置与 36 节课的导航顺序 |
| `docs/course/` | 各课 Markdown、状态、摘要与阅读时间 |
| `docs/labs.md`、`docs/project.md` | 浏览器实验与 Travel Search MVP |
| `docs/assets/data/catalog.json` | 浏览器、Python 和 Notebook 共用的合成目录 |
| `docs/assets/javascripts/`、`docs/assets/stylesheets/` | 原生组件、进度、图表和主题样式 |
| `overrides/`、`scripts/course.py` | 首页、目录、课文主题与课程元数据 |
| `examples/`、`docs/resources/` | Python 模块和 Jupyter Notebook |
| `templates/lesson.md` | 后续课程写作模板 |
| `scripts/`、`tests/`、`.github/workflows/pages.yml` | 资源同步、构建检查、测试与发布 |

`site/` 和 `docs/assets/vendor/` 是构建输出。更新 MathJax、Mermaid 或 Playwright 时同步更新 `package-lock.json`。更新合成目录时同时检查课文手算、首页演示、Notebook 和期望分数。

## 更新流程

1. 保持已有 Day URL 和顺序。用模板补全对应的 `docs/course/day-NN.md`，保留元数据里的 `day`。编辑未完成的章节时使用 `status: pending`。
2. 复算示例与预期输出，核对引用和 Bad Case。补全后设为 `status: ready`，填写 10–15 的 `minutes` 和一句 `summary`。首页与课程目录根据这组元数据更新状态与进度总数。
3. 按 [README](README.md#验证) 执行严格构建、链接检查、Python 示例、算法单测和 Chromium 测试。手动检查本课的手机排版、公式、折叠答案、前后课链接。修改初版课程数量或新增交互时同步更新相应断言。
4. 提交内容和对应测试，开 PR 后检查构建结果。合并 `main` 触发 Pages 部署，验收时打开线上新增课与相关实验。
