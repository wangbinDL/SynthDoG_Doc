# prod200k_layout — 20 万页合成数据的 MinerU 22 类版面标注层

版本 `sdd-layout-mineru22-v1`（2026-11-29）。源数据：`processed/synthdog_doc/prod200k/g1~g4/shards/*.parquet`（199,980 页）。
本目录**不复制图像**，按页名 `name` 与源 parquet 关联（另存 `image_sha256` 校验同一张图）。

## 目录

| 路径 | 内容 |
|---|---|
| `mineru_layout/g*/<shard>.jsonl` | MinerU2.5-Pro（`MinerU2.5-Pro-2604-1.2B`，ocr-serve v11，`ocr_serve` MinerU 适配器 `task=layout` → `layout_detect`）对每页的原始版面检测结果，即"中间布局检测框"。每行一个 ocr_serve Record：`record_id`=页名、`blocks`=[{type, bbox(0~1), angle, order}] |
| `layer/g*/<shard>.parquet` | 版面标注层，每页一行，字段见下 |

## layer 字段

- `layout_blocks`：**训练用的版面标签**（方案 D）。几何与阅读顺序 = 渲染引擎量出的精确框（不来自任何检测模型）；类别为真实训练包 1M×5 layout 任务同一套 MinerU 22 类。
  每块 `{type, bbox[x1,y1,x2,y2] 归一化 0~1（3 位小数，与团队 to_thousandths 同为 round）, angle, order, src, gt_idx, pad_x?}`。
  `src`：`gt`（真值类别直接映射）/ `gt+mineru_type`（真值框、类别取 MinerU 对同一区域的命名：image/chart、页眉 logo→header、广告等 abandon 区域）/ `gt_union+mineru_list`（list 容器，几何为成员真值框并集，放在末项之后，与 MinerU 后处理输出一致）。
  `gt_idx`：对应 `odb.layout_dets` 中按 order 排序后的下标；`pad_x`：可选的左右安全外扩量（约 0.1 行高、不越过同行相邻块），需要 MinerU 式边距时用 `bbox ± pad_x`。
- `layout_tagseq`：layout 任务答案（tag 序列 schema v3，千分位整数坐标，序列位置 = 阅读顺序，`<angle>` 仅非 0 时输出）；与 `docparse.select.unfiltered.serialize_blocks` + `docparse.export.serialize.layout_tagseq` 从 `layout_blocks` 生成的结果一致，可用 `docparse.evaluate.tagseq.parse_tagseq` 解析。
- `mineru_layout`：MinerU 原始预测（命名已归一：list_item→text、equation_block→equation、doc_title/paragraph_title→title，丢弃 formula_number/inline_formula）；`mineru_status`。
- `mineru_agree_f1`：该页 `layout_blocks` 与 `mineru_layout` 的类别感知 F1@IoU0.5；`mineru_degraded` = 一致率 < 0.7。
  ⚠️ 这只是给 `mineru_layout` 用的告警：**不要**按它过滤 `layout_blocks`（会系统性删掉阿/乌/波斯文与试卷页，那里是 MinerU 自己出错）。
- `n_dropped_offpage`：被翻拍透视变换整块推出画面、因而丢弃的真值块数（全量 14 块：13 个翻拍页边缘的页眉 / 页码，1 个正文块，即 newspaper__hi__v7__0967 的 Markdown 里有一段图中看不到的文字）；
  `n_partly_offpage`：超过 10% 面积在画面外的真值块数（文字被裁掉一部分；全量 119 块 / 93 页，其中 90 页是翻拍）。
- 其余：`name, lang, doc_type, branch, width, height, n_blocks, n_from_mineru_type, n_list, image_sha256, src_shard, version`。

## 转换规则（D）

ODB 16 类 → MinerU 22 类：text_block→text、title→title、figure→image（MinerU 判 chart / 页眉 logo 时取其命名）、figure_caption→image_caption、figure_footnote→image_footnote、table / table_caption / table_footnote 同名、equation_isolated→equation（同行公式编号并入公式框，并框不得吞入其他块）、header / footer / page_number / page_footnote 同名、reference→ref_text、abandon→MinerU 对该区域的命名，否则 aside_text、code_txt→code。
MinerU 报 90/270 度且真值框高宽比 > 1.5 的块沿用其角度（试卷页边竖排注释）。坚持真值语义、不跟 MinerU 的地方：text/title 层级、行内公式整行判 equation、阿/乌/波斯文段落逐行拆分。

## 验收（2026-11-29 03:04，`verify_layer.py`）

199,980 页 = 源 parquet 199,980 页：缺失 0、多余 0、重复 0；全部 tag 序列用团队 `parse_tagseq` 逐页解析与块一致，类型都在 MinerU 22 类内，
千分位坐标合法、阅读顺序为排列；MinerU 原始框覆盖 100%（1 页 MinerU 返回空）。共 465.5 万块：真值直接映射 445.9 万、
取 MinerU 命名 14.7 万、list 容器 4.9 万。tag 序列长度中位 759 字符、P99 5,153、最大 8,253。
与 MinerU 的逐页一致率（类别感知 F1@0.5）按语种：拉丁语种 0.89~0.91、中日韩 0.86~0.89、印地 0.87、孟加拉 0.84、泰 0.80、
阿拉伯 0.64、波斯 0.62、乌尔都 0.36（MinerU 在这三种语言上把段落拆成逐行、把含行内公式的行当公式）。

## 为什么这样做（评测摘要，详见门户"布局框"页）

合成评测集 1,980 页对精确真值：MinerU2.5-Pro F1@0.5/0.75 = 0.858/0.725，PP-DocLayoutV3 0.863/0.740，GPT-6.1-Sol（434 页）0.898/0.697 且切字 11%；阿/乌/波斯文上 MinerU 丢字或错分约 15%。
把框换成任何检测框都会降低几何质量，所以几何保留渲染真值，只把类别与容器约定对齐 MinerU。与 MinerU 自身输出相比（拉丁 + 数字原生页），D 的类型一致 0.959、类别感知 F1 0.891。
MinerU 单次版面检测与 two_step 后处理块一致 F1@0.5 = 0.990（命名归一后类型一致 0.998）。

## 已知局限

- 翻拍页的框是透视四边形的外接矩形，相邻块会有少量重叠（合成评测集上 3.1% 的字被两个框覆盖；数字原生 0.1%）；需要精确裁块时用 `odb` 中的四点 poly。
- 图形细分（image/chart）与 abandon 区域命名依赖 MinerU；MinerU 没检测到时按 image / aside_text 兜底。
- 下游效果（无合成 layout / A / D / B 臂对照）尚未训练验证。

代码：仓库 `synthdog_doc/scripts/layout/`（`to_mineru22.py` 转换、`mineru_prod.py` MinerU 推理、`build_layout_layer.py`、`verify_layer.py`、评测 `box_metrics.py` / `agreement.py`）。
