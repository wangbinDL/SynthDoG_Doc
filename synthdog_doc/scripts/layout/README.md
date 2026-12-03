# scripts/layout — 版面框来源评估与 MinerU 22 类标注层

合成页的块框 / 行框是渲染引擎量出的精确真值。这里的脚本回答两个问题：检测模型（MinerU2.5-Pro、PP-DocLayoutV3、GPT-6.1-Sol）
的框离真值有多远；怎样给合成页产出与真实训练包同一套框体系（MinerU2.5-Pro 22 类、tag 序列 v3）的版面标签。结论与数字见门户「布局框」页。

| 脚本 | 作用 |
|---|---|
| `to_mineru22.py` | 渲染真值（ODB 16 类）→ MinerU 22 类块。A：只用规则；D：再用 MinerU 对同页的预测补约定（chart / image / 页眉 logo、abandon 命名、list 容器、旋转角），MinerU 不移动任何框 |
| `pp_layout_client.py` | PP-DocLayoutV3 服务（ocr-serve `serve_layout.sh`）批量取框 |
| `llm_boxes.py` | 网关大模型按 MinerU 22 类出框（默认 GPT-6.1-Sol；像素坐标明显好于 0~1000 网格） |
| `mineru_prod.py` | 用 ocr_serve 的 MinerU 适配器跑生产 parquet 分片（内嵌图像），每分片一个 JSONL，原子写入、可续跑 |
| `box_metrics.py` | 对真值打分：匈牙利 IoU 匹配 P/R/F1@0.5/0.75、粗类一致、拆合率、公式 / 表 / 图整块裁切率、阅读顺序 τ、文字行 lost / clip |
| `agreement.py` | 教师兼容性：候选标签与 MinerU 自身输出的 22 类一致度（不是质量分） |
| `mineru_conventions.py` | MinerU 怎样命名 / 分组真值已知的元素（列表、公式编号、图形、RTL 逐行拆分） |
| `report.py` | 跑全部对比并写 `summary.json`（含页级配对 bootstrap 置信区间） |
| `build_layout_layer.py` / `verify_layer.py` | 生成 20 万页标注层并验收（键差集、重复、团队 tag 序列解析器逐页解析、词表、坐标、阅读顺序） |
| `viz_pages.py` | 同页多来源叠框对比图 |

门户页由 `scripts/build_portal_layout.py` 生成。

```bash
# 评测（MinerU / PP 在 ocr-serve 镜像的 GPU worker 上跑，见 /data/synthdog-doc/layoutbox-1129/scripts/*worker*.sh）
python3 scripts/layout/llm_boxes.py --manifest syn1980_manifest.jsonl --ids sol_syn_ids.txt \
    --model gpt-6.1-sol --effort high --coord pixel --out sol_high_syn.jsonl --concurrency 8
LAYOUTBOX_RESULTS=/data/synthdog-doc/layoutbox-1129/results python3 scripts/layout/report.py

# 生产：每张卡一个 MinerU 服务（ocr-serve v11），--task layout 即 layout_detect
python3 scripts/layout/mineru_prod.py --glob '/mnt/wangbin02-jfs/processed/synthdog_doc/prod200k/g*/shards/*.parquet' \
    --part 0/4 --out-root /mnt/wangbin02-jfs/processed/synthdog_doc/prod200k_layout/mineru_layout --task layout
python3 scripts/layout/build_layout_layer.py --shards prod_shards.txt \
    --mineru-root .../prod200k_layout/mineru_layout --out-root .../prod200k_layout/layer --procs 48
python3 scripts/layout/verify_layer.py --src-glob '.../prod200k/g*/shards/*.parquet' --layer-root .../prod200k_layout/layer \
    --out layer_verify.json
```
