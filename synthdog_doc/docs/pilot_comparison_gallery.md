# 在门户上比较模型和同页输出

[模型对比与同页实例](https://mmdata-wb.iap.platform.shaipower.com/docintel/synthdog-doc/pilot-progress/model-comparison.html)与[正式评测表](https://mmdata-wb.iap.platform.shaipower.com/docintel/synthdog-doc/benchmark.html)使用同一份成绩：浏览器读取正式页面提供的 48 行 CSV（8 个参考模型 × 3 套 + 试点底座与 A/B/C × 2 种预测 × 3 套）。实测的 0 与尚未核验的空值分开；页面不单独维护分数。参考模型保留各自设置，Qwen 试点均用相同 16K 输出上限。

每套评测展示三个固定样例（表格、独立公式、正文），共九张不同的原图。选页规则只读取原标注和语言，不取模型输出或分数：按程序中固定的语言范围过滤，每类选择非忽略且有可见文字或标记的页面，按固定字符串和原始文件名的 SHA-256 排序；同页选择该类别中面积最大的可见标注框。每页可并排选八个参考模型和试点的八条预测路径。正文示例显示最多 700 个页首字符；表格、公式优先显示首次命中标记起的最多 650 字符，页首可展开。该标记不一定对应图上的焦点框。没有找到标记不代表识别错误。

图上的焦点框来自评测标注。切换到某组的框后，显示该组两阶段实际送去识别的区域：按固定推理版本重放坐标换算和裁块边界，并逐项核对保存的请求编号与阅读次序。没有使用标注框辅助推理。标注文字为节选且默认折叠，不提供全量评测答案。示例只用于解释行为，不作为模型排名的依据。

[三套评测的文字、公式与表格分项](https://mmdata-wb.iap.platform.shaipower.com/docintel/synthdog-doc/benchmark.html#score-components)与综合分 CSV 取自同一批评分记录。展开任一评测集即可查看八个参考配置及八条试点预测路径，也可点开对应的正文、公式或表格原页。各分项均换算为 0–100，按未舍入值等权合成总分；按配置一致的整页预测分解 A 与原模型的差距。

复现时，在挂载冻结预测和评分输入的 CPU 节点运行 `scripts/pilot_comparison_gallery.py --root <试点工作目录> --assets <挂载的试点资产> --refs <参考评分运行目录> --out <新版公开样例目录> --receipt <独立留存的核验文件>`。将公开目录中的九张预览和 `examples.json` 放到原门户 `pilot-progress/model-comparison-v1/`，HTML、JS 取自本仓 `synthdog_doc/portal/`，保留同目录相对链接。核验文件与原始预测不属于网页资产。

[可打印成绩单](https://mmdata-wb.iap.platform.shaipower.com/docintel/synthdog-doc/pilot-progress/final-comparison.html)把同配置试点、八个参考模型与 18 个配方间的配对差值放在一页。其中固定使用 A 整页直出，分别给出它与每套评测上参考模型最高分的差距。参考模型沿用各自配置，这三项是实测分差，没有作跨模型显著性检验。`scripts/pilot_final_page.py` 从正式 CSV 与已审阅的试点报告生成；若 48 个成绩缺任一项，或两份来源的数字与评分标记不一致，发布程序会拒绝生成。

[进度页](https://mmdata-wb.iap.platform.shaipower.com/docintel/synthdog-doc/pilot-progress/latest.html)在交付后保留最后一次观测和此前各小时的入口。复现结训快照：在打印版与签字 Markdown 已经通过浏览器下载核验后，用 `pilot_hourly_report.py --root <试点目录> --out <门户的 pilot-progress 目录> --final-receipt <打印版的浏览器回执>` 发布。它核对两份下载文件和全部配方间比较才结束小时汇报；此前的日期归档保留。
