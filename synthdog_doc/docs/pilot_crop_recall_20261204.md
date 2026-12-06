# 两阶段裁块能找回多少正文、行间公式和表格？

这是 2026-12-04 对未微调、B、C 三份权重已保存预测所做的定位诊断。正式的端到端分数仍见[试点对照表](pilot_three_arm.md)。

| 评测集 | 权重 | 实际识别裁块数 | 正文命中/标注 | 行间公式命中/标注 | 表格命中/标注 | 三类召回 @0.50 | 三类召回 @0.75 |
|---|---|---:|---:|---:|---:|---:|---:|
| 原始 OmniDocBench（1,651 页） | 未微调 | 50,472 | 3,553 / 16,520 | 21 / 2,066 | 173 / 665 | 19.46% | 13.86% |
| 原始 OmniDocBench（1,651 页） | B | 0 | 0 / 16,520 | 0 / 2,066 | 0 / 665 | 0.00% | 0.00% |
| 原始 OmniDocBench（1,651 页） | C | 32,299 | 12,825 / 16,520 | 814 / 2,066 | 570 / 665 | 73.81% | 58.96% |
| 多语言合成（1,980 页） | 未微调 | 51,358 | 6,853 / 29,705 | 45 / 411 | 107 / 422 | 22.94% | 15.37% |
| 多语言合成（1,980 页） | B | 0 | 0 / 29,705 | 0 / 411 | 0 / 422 | 0.00% | 0.00% |
| 多语言合成（1,980 页） | C | 44,849 | 29,012 / 29,705 | 411 / 411 | 422 / 422 | 97.73% | 84.45% |

正文、公式、表格三列使用 IoU ≥ 0.50。统计以区域为单位，三类合计按标注数加权，正文占大多数。合成集上的命中不能推作真实文档的命中；正式真实集不做本项几何诊断。

计算口径在读取诊断结果前[固定](../configs/pilot/ocr_crop_recall_20261204.json)。核对了冻结的图片字节、图像尺寸、页面集合、已有布局输出和实际识别清单。用正式流程的解析、跳过容器规则和四像素留边还原送去识别的裁块。按同页、同识别任务，在阈值上求一对一最大匹配数；两种独立匹配算法逐页交叉核对。非忽略的正文 `text_block`、行间公式 `equation_isolated` 和表格 `table` 用裁到页内的外接矩形，阈值等号算命中。空页、截断页照常保留。

未把标题、图片、图注、页眉等当作这三类区域，也未估计查准率、转写正确率或阅读顺序。把一个完整段落切成多行有可能没有单个裁块达到阈值。单个种子、不同训练预算；这是一项流程诊断，不是官方布局指标，不能独立决定生产扩量。

[各项计数与数据摘要](pilot_crop_recall_20261204.json) · [复算脚本](../scripts/pilot_crop_localization.py) · [在线表](https://mmdata-wb.iap.platform.shaipower.com/docintel/synthdog-doc/benchmark.html#pilot-crop-recall)

复算时，`PILOT_ASSETS` 指向本试点已冻结的产物根，`PILOT_RUNTIME` 是同一推理版本的代码目录。在可读这些文件的 CPU 节点从仓库根目录运行以下命令，输出路径须尚不存在：

```sh
python3 synthdog_doc/scripts/pilot_crop_localization.py \
    --plan synthdog_doc/configs/pilot/ocr_crop_recall_20261204.json \
    --contract "$PILOT_ASSETS/eval_contract_v2" --runtime "$PILOT_RUNTIME" \
    --inference "$PILOT_ASSETS/eval_inference" --reports "$PILOT_ASSETS/reports" \
    --out crop_recall.json
```
