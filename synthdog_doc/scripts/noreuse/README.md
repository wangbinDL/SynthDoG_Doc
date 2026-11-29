# 不复用内容库：10% 试点的运行脚本

2026-11-29 试点（20 语 × 9 类 × 111 页）用到的运行脚本。工作目录是 `/data/synthdog-doc/packs-1129/`，脚本里的路径都按这个目录写死，换一批数据时改路径即可。门户「不复用内容库」页有结果和说明。

按运行顺序：

| 步骤 | 脚本 | 说明 |
|---|---|---|
| 1 生成内容包 | `gen_packs.sh`、`gen_packs_exam60.sh` | 调用 `scripts/content/gen_packs.py`；可以断点续跑 |
| 2 编辑新闻 | `news_edit.sh` | 调用 `scripts/content/news_edit.py`，各语言的篇数按实测可用率设定 |
| 3 配图、补充图表 | `enrich_all.sh`、`photos_news.sh` | 调用 `photo_assign` 和 `pack_enrich`（`--content` 指向 content_v2） |
| 4 查重、隔离评测集 | — | 依次运行 `scripts/content/audit_neardup.py` 和 `finalize_library.py`，后者写出剔除清单 |
| 5 计划 | — | 运行 `scripts/content/plan_stream.py --exclude-ledger <剔除清单>` |
| 6 渲染 | `pilot_render.sh`、`launch_cpu.sh` | 在 CPU worker 上运行，每次处理计划的一部分；产物写到 JFS；已有的分片会跳过 |
| 7 验收 | `verify_noreuse.py`、`dup_detail.py`、`reuse_equal_scale.py` | 检查是否每个分片都在、计划和元数据记录能否对上、段落重复率，以及重复来自哪里；最后一个脚本按相同规模测旧做法的重复率 |
| 8 门户 | `portal_samples.py` | 生成样张缩略图；页面本身由 `scripts/build_portal_p2.py --only noreuse` 生成 |
| 进度 | `status.py` | 从文件里读出内容库、任务和花费的实际数字，不做估算 |
