# Fun-Search · 搜索算法实践

用旅游商品搜索学习倒排索引、查询理解、向量召回、排序评估、LLM 搜索、Agentic Search 和生成式检索。课程共 36 天，目前开放 Day 1–16、Day 18、Day 19 和 Day 21。补充课讲解 Softmax 与交叉熵（Day 9.1）、LogQ 校正（Day 10.1）、向量索引工程（Day 12.5）、IVF-PQ（Day 12.6）、订单归因（Day 15.5）和 Elasticsearch 索引构建（Day 21.5）。排序阶段在 Day 19 收尾，Day 21 开始讲解 LLM 抽槽。

[进入课程网站](https://abyssstaror.github.io/fun-search/) · [课程目录](docs/course/index.md) · [算法实验](docs/labs.md) · [Travel Search MVP](docs/project.md)

站点使用 Material for MkDocs。MathJax 和 Mermaid 资源随构建产物一起部署。算法实验页演示 TF-IDF、BM25 和向量余弦相似度，Day 15.5 提供归因窗口模拟与离线指标实验，Day 16 提供召回分数对照和 CTR 平滑模拟，Day 21 提供槽位召回、延迟和缓存实验。学习进度保存在当前浏览器的 localStorage。

## 本地启动

安装 Python 3.12 和 Node.js 22 或更新版本。进入仓库根目录，创建 Python 虚拟环境。

```bash
python -m venv .venv
```

在 macOS 或 Linux 上激活环境。

```bash
source .venv/bin/activate
```

在 Windows PowerShell 上激活环境。

```powershell
.\.venv\Scripts\Activate.ps1
```

安装依赖、同步本地渲染资源并启动站点。

```bash
python -m pip install -r requirements.txt
npm ci
npm run assets
python -m mkdocs serve
```

浏览器打开 [本地预览](http://127.0.0.1:8000/fun-search/)。修改 Markdown 会触发重新构建。

## 运行 Travel Search MVP

命令行示例使用 Python 标准库，读取一份共享的合成商品目录。

```bash
python -m examples.travel_search "西湖 酒店" --method tfidf
python -m examples.travel_search "杭州酒店 700元以内 必须可退款" --method bm25
python -m examples.travel_search "带娃住宿" --method dual --top-k 2
```

也可以在仓库内通过 JupyterLab 打开 [Travel Search Notebook](docs/resources/travel-search.ipynb)，然后运行全部单元格。

```bash
python -m pip install jupyterlab
python -m jupyterlab
```

## 验证

在已激活的虚拟环境和仓库根目录运行。Linux 上可给浏览器安装命令加上 `--with-deps`。

```bash
npm run assets
python -m mkdocs build --strict
python scripts/check_site.py
python -m unittest discover -s tests
npm test
npx playwright install chromium
npm run test:browser
```

也可以将环境变量 `PLAYWRIGHT_CHROMIUM_CHANNEL` 设为 `chrome`，使用本机已安装的 Chrome 运行浏览器测试。

- 严格构建检查导航和 Markdown 引用，站点检查器验证构建产物里的站内链接、锚点、资源和 36 节课的搜索索引条目。
- Python 测试执行可独立运行的标准库课文代码块和 Notebook 代码单元。Day 11、12.6 的 Faiss 实验和 Day 15 的排序训练可按课文安装可选依赖后运行。JavaScript 单元测试核对分词、评分、参数边界、零向量、归因窗口与排序指标。
- Chromium 测试从 `/fun-search/` 子路径访问站点，覆盖中文搜索、学习进度、上一课与下一课、代码复制、测验解析、交互实验、公式、图表、主题切换和手机宽度。
- 更新课文时逐条打开外部文献，核对作者、标题、年份与正文中的结论。外部来源检查随内容审阅执行。

## GitHub Pages 部署

1. 在仓库的 **Settings → Pages** 中，将 **Build and deployment → Source** 设为 **GitHub Actions**。
2. 合并到 `main`。也可以在 **Actions → Build and deploy Fun-Search** 手动运行，分支选择 `main`。
3. 等待 `build` 和 `deploy` 作业通过。从 `github-pages` 环境打开部署地址。

工作流在 PR 上构建和测试。`main` 通过验证后，会把 `site/` 作为 Pages 工件发布。若发布目标使用不同仓库名或自定义域名，更新 `mkdocs.yml` 的 `site_url`、`repo_url`、`repo_name`、`edit_uri`，以及 `scripts/check_site.py` 和 `playwright.config.mjs` 的站点地址与路径。

CI 固定使用 Ubuntu 24.04，以匹配锁定版本的 Playwright 和 Chromium。升级 Playwright 时同时复核运行镜像。

[部署工作流](.github/workflows/pages.yml) · [GitHub Pages 自定义工作流文档](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)

### 线上地址访问超时

GitHub Pages 在公网提供站点。本地 `127.0.0.1:8000` 用于开发预览。先确认 [发布工作流](https://github.com/AbyssStaror/fun-search/actions/workflows/pages.yml) 的 `build` 和 `deploy` 都通过。

Windows 上可以用下面两条命令比较当前路由和直连。第二条命令仅在本次请求里跳过该域名的代理。判断站点是否响应时，以目标站的 `200 OK` 为准。`200 Connection established` 表示代理隧道已建立。

```powershell
curl.exe -I --max-time 15 https://abyssstaror.github.io/fun-search/
curl.exe -I --max-time 15 --noproxy abyssstaror.github.io https://abyssstaror.github.io/fun-search/
```

如果第一条超时、第二条返回 HTTP 200，可以在代理客户端为 `abyssstaror.github.io` 增加一条优先匹配的域名直连规则，再打开课程网址。如果直连也超时，可以换一个网络或能访问 GitHub Pages 的代理节点复查。 [Mihomo 域名分流规则](https://wiki.metacubex.one/en/config/rules/)

## 更新课程

用 [课程模板](templates/lesson.md) 补充待更新课程，依照 [AGENTS.md](AGENTS.md) 检查手算、代码与引用。顶部导航和模块顺序由 `mkdocs.yml` 维护，已开放状态与阅读时间来自每课的 Markdown 元数据。

技术书籍式阅读结构参考 Datawhale 的 Fun-Rec。Fun-Search 的课程、样例和实现围绕合成旅游项目独立编写。 [Fun-Rec](https://datawhalechina.github.io/fun-rec/index.html)
