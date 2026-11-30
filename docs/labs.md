# 算法实验

修改查询、参数或向量，查看得分是怎样算出来的。词项实验共用 [Travel Search MVP](project.md) 的三条合成商品，展示零分商品便于对照。

## TF-IDF { #tf-idf }

先用「西湖 酒店」核对总分，再改成「亲子 酒店」。观察同一个词项的 DF 和 IDF 如何随词项改变，同一个词在不同商品中的 TF 如何改变。 [阅读 Day 3](course/day-03.md)

<div class="fs-lab" role="region" data-rank-lab="tfidf" aria-label="TF-IDF">
  <form>
    <div class="fs-lab-query">
      <label>
        查询词
        <input type="text" name="query" value="西湖 酒店" maxlength="80" autocomplete="off">
      </label>
      <button type="submit">计算 TF-IDF</button>
    </div>
    <div class="fs-lab-presets">
      <button type="button" data-query-example value="酒店 酒店">重复词项</button>
      <button type="button" data-query-example value="滑雪">库外查询</button>
    </div>
  </form>
  <p class="fs-lab-summary" data-lab-summary role="status">正在读取合成商品…</p>
  <div class="fs-lab-table" tabindex="0" role="region" aria-label="TF-IDF 得分表">
    <table>
      <thead><tr><th scope="col">商品</th><th scope="col">词数</th><th scope="col">总分</th><th scope="col">逐词贡献</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>
  <noscript>启用 JavaScript 后可修改查询并计算得分。</noscript>
</div>

## BM25 { #bm25 }

把 $b$ 拖到 0 来关闭长度因素，再把 $k_1$ 拖到 0，观察同一词项的词频差异何时失去影响。分数按完整精度排序，表格显示三位小数。 [阅读 Day 4](course/day-04.md)

<div class="fs-lab" role="region" data-rank-lab="bm25" aria-label="BM25">
  <form>
    <div class="fs-lab-query">
      <label>
        查询词
        <input type="text" name="query" value="西湖 酒店" maxlength="80" autocomplete="off">
      </label>
      <button type="submit">计算 BM25</button>
    </div>
    <div class="fs-lab-controls">
      <div class="fs-lab-control">
        <label for="bm25-k1">k₁ 词频饱和</label>
        <input id="bm25-k1" type="range" name="k1" min="0" max="3" step="0.05" value="1.2">
        <output for="bm25-k1" aria-hidden="true">1.20</output>
      </div>
      <div class="fs-lab-control">
        <label for="bm25-b">b 长度归一化</label>
        <input id="bm25-b" type="range" name="b" min="0" max="1" step="0.05" value="0.75">
        <output for="bm25-b" aria-hidden="true">0.75</output>
      </div>
    </div>
    <div class="fs-lab-presets">
      <button type="button" data-query-example value="酒店">只看「酒店」</button>
      <button type="button" data-query-example value="杭州门票">试试「杭州门票」</button>
    </div>
  </form>
  <p class="fs-lab-summary" data-lab-summary role="status">正在读取合成商品…</p>
  <div class="fs-lab-table" tabindex="0" role="region" aria-label="BM25 得分表">
    <table>
      <thead><tr><th scope="col">商品</th><th scope="col">词数</th><th scope="col">总分</th><th scope="col">逐词贡献</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>
  <noscript>启用 JavaScript 后可调整参数并计算得分。</noscript>
</div>

## 向量余弦相似度 { #cosine }

图上绿色是查询向量 $q$，紫色是商品向量 $d$。先选同向，再缩短其中一根向量，观察点积、夹角和余弦。把任意一根向量的两个分量都调为 0，观察零向量的结果。 [阅读 Day 7](course/day-07.md)

<div class="fs-lab" role="region" data-cosine-lab aria-label="向量余弦相似度">
  <div class="fs-cosine-layout">
    <div class="fs-lab-controls">
      <div class="fs-lab-control">
        <label class="fs-vector-ref" for="cos-qx">查询 qₓ</label>
        <input type="range" id="cos-qx" min="-1" max="1" step="0.1" value="0.6">
        <output for="cos-qx" aria-hidden="true">0.6</output>
      </div>
      <div class="fs-lab-control">
        <label class="fs-vector-ref" for="cos-qy">查询 qᵧ</label>
        <input type="range" id="cos-qy" min="-1" max="1" step="0.1" value="0.8">
        <output for="cos-qy" aria-hidden="true">0.8</output>
      </div>
      <div class="fs-lab-control">
        <label class="fs-vector-comparison" for="cos-dx">商品 dₓ</label>
        <input type="range" id="cos-dx" min="-1" max="1" step="0.1" value="0.8">
        <output for="cos-dx" aria-hidden="true">0.8</output>
      </div>
      <div class="fs-lab-control">
        <label class="fs-vector-comparison" for="cos-dy">商品 dᵧ</label>
        <input type="range" id="cos-dy" min="-1" max="1" step="0.1" value="0.6">
        <output for="cos-dy" aria-hidden="true">0.6</output>
      </div>
    </div>
    <svg class="fs-vector-plot" viewBox="0 0 240 240" role="img" aria-label="查询向量和商品向量的二维坐标图">
      <defs>
        <pattern id="fs-vector-grid" width="18" height="18" patternUnits="userSpaceOnUse" x="12" y="12">
          <path class="grid" d="M0 0H18 M0 0V18" fill="none"/>
        </pattern>
        <marker id="fs-arrow-q" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4" markerHeight="4" orient="auto">
          <path class="ref" d="M0 0 10 5 0 10Z"/>
        </marker>
        <marker id="fs-arrow-d" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4" markerHeight="4" orient="auto">
          <path class="comparison" d="M0 0 10 5 0 10Z"/>
        </marker>
      </defs>
      <rect x="12" y="12" width="216" height="216" fill="url(#fs-vector-grid)"/>
      <path class="axis" d="M12 120H228 M120 12V228" fill="none"/>
      <line class="vector comparison" x1="120" y1="120" x2="192" y2="66" marker-end="url(#fs-arrow-d)" data-vector-comparison/>
      <line class="vector ref" x1="120" y1="120" x2="174" y2="48" marker-end="url(#fs-arrow-q)" data-vector-reference/>
    </svg>
  </div>
  <div class="fs-lab-presets">
    <button type="button" data-vector-example value="1,0,0.5,0">同向</button>
    <button type="button" data-vector-example value="1,0,0,1">正交</button>
    <button type="button" data-vector-example value="1,0,-1,0">反向</button>
    <button type="button" data-vector-example value="1,0,0,0">零向量</button>
  </div>
  <p class="fs-cosine-output" data-cosine-result role="status"></p>
  <p class="fs-lab-summary" data-dot-result></p>
  <noscript>启用 JavaScript 后可调整分量并计算余弦。</noscript>
</div>
