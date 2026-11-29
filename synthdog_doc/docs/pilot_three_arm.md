# Qwen3.5-4B 三组试点

本轮比较完整数据配方。三组均从原始 `Qwen3.5-4B`（非 `-Base`）初始化，分别使用：

| 组 | 数据 |
|---|---|
| A | 现有五任务真实训练包（过滤前各 1M，共 5M）+ 共同合成整页 |
| B | 共同合成整页 |
| C | 共同合成整页 + 合成页布局 + 文本/公式/表格裁块 |

合成输入初筛：208,980 页中保留 205,142 页；最终数量须以审计和冻结清单为准。
三组共同整页由整页/布局可用性、评测重合排除和同任务去重共同确定，三组页 ID 集合必须完全一致。
裁块来自合成数据已有的布局坐标，推理时的二阶段评测只能使用模型预测框，不读取标注框。
本轮不扩大正式合成生产。

## 训练与数据契约

- `audit_pilot_training.py`：CPU worker 全量解码训练图像，检查任务、布局范围、模型 tokenizer 长度、已知评测图文重合。
- `freeze_pilot_recipes.py`：已知真实文档命中评测时排除同文档；处理同任务重复/答案冲突；冻结共同整页集合；物化 128 个等长且混合来源的分片。
- `verify_pilot_recipe_files.py`：冻结后全量核对最终分片与 PLAN 的实例集合、任务、标签、提示词和补齐实例，复核每个文件摘要；每片固定抽检 8 处图像字节，不将抽检称作全量再次解码。
- `pilot_verified_sft.py`：拿到 GPU 后复核训练文件、原模型和运行代码摘要，锁定 GBS256 与训练参数；训练全程持有共享锁，排除已登记生产器并发改写。三组配置必须填入实际验收生成的 `TRAINING_READY.json` 摘要，预备配置中的占位值不能放行训练。
- `pilot_sft.py`：沿用 step-dataloop `submit.sh` 和 `sab_sft` 分片入口；每次成功训练 microbatch 后记录实例 ID 与真实监督 token 数，严格检查有限 loss、重复实例、提前耗尽和最终步数。
- `verify_pilot_consumption.py`：结训后在 CPU worker 核对各 rank 消费实例的并集与冻结 PLAN 完全相等；仅核计数不算通过。
- `accept_pilot_training.py`：结合平台成功终态、客户端退出、消费记录、最终存点完整性和实际保存的训练参数验收。`prepare_pilot_training_ready.py` 把最终数据验收与预选长样本诊断的身份、步数、长度和任务覆盖绑定后，才生成正式训练准入记录。
- checkpoint 单独核验配置、权重分片和最终保存记录；所有大数据和 checkpoint 写 JFS。

当前诊断配置为 8 H800、GBS 256、每卡 microbatch 1、累积 32、固定种子 42、学习率 1e-5、cosine、warmup 3%、bf16/ZeRO-2，冻视觉编码器/对齐层、训练语言模型部分。训练图像上限 4MP、上下文上限 16384、答案预检上限 8192、packing=false、padding_free=true、thinking=false、严格编码失败即停。
分布式预算支持 8/16/32/64 卡，累积次数相应为 32/16/8/4，保持 GBS256 和每组一遍数据；每 rank 两个数据读取进程。拓扑变化会改变规约次序，不能声称数值逐位等价。正式拓扑须实际分配并通过同拓扑消费核验。
每组一遍有效数据，最多增加 255 个显式记录的补齐实例；这些实例会参与混排，`is_tail_repeat` 表示补齐身份，不保证物理位置在末尾。三组训练量和有效 token 数不同，不声称等算力或仅隔离单一机制。
正式配置以已通过 GPU 冒烟后的快照为准。32 条处理器探针只用于模板/长度标定，不宣称全量处理器实编码。精确图像字节与长文本重合、已知文档身份的检查不证明未知来源文档完全独立。

## 评测与展示

每组最终 checkpoint 做一阶段整页预测和二阶段预测，在官方 OmniDocBench 1651 页、多语言合成 1980 页、多语言真实 1883 页评分，共 18 项；同时保留原始模型基线。
整页综合分为 `((1-text_edit)+formula_cdm+table_teds)/3*100`，阅读顺序单独报告。
分数比较必须固定评分器、图像分辨率、提示词和生成设置，并报告失败、拒绝、截断、匹配回退以及正常结束页面的分数变化。
本轮前后比较统一使用 16K 生成上限、4MP 图像、关闭 thinking，并补测原始模型在两种预测方式下的同配置基线。既有模型参考分保留各自原设置；其中原始 Qwen3.5-4B 使用 8K 输出、16K 上下文和英语详细 OCR 指令。本轮采用与五任务训练一致的中文指令、16K 输出、64K 上下文，批处理设置也有变化；不能将两批分数直接相减，也不能把差异归于输出上限这一个因素。
试点表包含两行原始模型基线和三组各两行预测结果；只有 `status=verified` 的分数可发布，且数据/标注 SHA、`ruler_id`、`setting_id`、预测方式和页数全部一致才显示相对同预测方式基线的分差。
合成评测与训练共享模板和内容池，属于域内诊断；真实多语标签来自模型共识，需保留来源与留一法限制。

`compare_pilot_scores.py` 在已核验的逐页分数上做配对比较，不改评分器。三个分项继续使用各自的有效页分母；分母集合不一致时拒绝计算差值。报告总分差、两边均正常非空页的分差、按两边是否截断划分的四组贡献，以及 10,000 次配对重抽样的 95% 区间。某个子集缺少公式或表格时不填写该子集的综合分。官方集沿用既有文档文件名聚类规则并统计无法识别文档的单页回退；真实多语集在全清单中统一解析文档 ID 与 PDF 摘要的别名，拒绝身份冲突及页面映射碰撞；合成集按页重抽样，其区间未覆盖共享模板、内容池带来的相关性。重抽样区间以三项分母均非零为条件；有效抽样不足 95% 时不报区间。所有区间只描述评测样本波动，不包含训练种子或重复推理波动。

官方公开榜单和本项目官方数据集实测值分开显示；缺失结果显示待测，不能填写 0 或推测分数。
用户指定的既有门户：`https://mmdata-wb.iap.platform.shaipower.com/docintel/synthdog-doc/benchmark.html`。

评测实现与证据：

- `freeze_pilot_eval.py` 固定完整的 5,514 页、图片字节哈希、GT 哈希、五任务提示词和运行代码；真实集按实际来源寻找图片，必要时物化到版本化 JFS 路径。最终目录在整份产物齐全后发布，同时生成不参与正式评分的 24 页冒烟子集。
- `run_pilot_eval.py` 每个模型用一台 8 卡节点分片，生成整页、预测布局、裁块识别和拼页的原始输出。它核对所有页面身份、GT、图像及代码，并核对实际解码参数；按输出目录加锁，防止多个客户端重复写入。
- `pilot_twostage.py` 固定裁块 pad=4、按输出位置生成唯一 ID、稳定阅读顺序、不限制块数；只读取完整 JSON 对象或截断数组中的完整前缀。`bbox` 固定为 0–1，Qwen 原生 `bbox_2d` 固定为 0–1000；两字段并存、越界、非有限或退化框不裁图。有限中英文类别表和既有容器过滤对原始模型与三组存点统一使用。`type` 优先于 `label`；缺失类别但有字符串 `text_content` 的块只作为文字识别任务，附带文字不进入最终输出。空页保留，参数和代码摘要进入评测版本。
- 首次 24 页诊断暴露了原生坐标字段与旧解析器不兼容；旧诊断和合同保留，不作为效果结论。正式评测使用通过裁块、识别、拼页验证的新合同，类别表在全量开始前冻结，不按分数修改。
- `prepare_benchmark_score_inputs.py` 保留完整预测尝试和终止状态，固定评分输入快照。`verify_benchmark_scores.py` 核对完整页面集合，先在页内聚合公式/表格，再复算总体三分项，防止元素多的页被重复加权。
- 本次生成设置固定为 4MP、16384 output、65536 context、temperature=0、seed=0、thinking=false、repetition_penalty=1.1、presence/frequency penalty=0、TP1；相同设置才比较增益。超时匹配回退须标注，不能用“正常完成”掩盖。

隔离运行目录由 `build_pilot_eval_runtime.py` 构建。它校验上游辅助模块摘要，只在副本应用 `patches/pilot_vllm_generation.patch`，显式传入 seed/temperature 并记录实际生成参数。构建后 11 个文件的摘要与已冻结运行目录逐一一致；不修改共享推理器。

```bash
python3 synthdog_doc/scripts/build_pilot_eval_runtime.py \
  --upstream-evaluate <step-dataloop>/pipeline-docparse/src/docparse/evaluate \
  --upstream-twostage <existing-two-stage-tools> --out <new-runtime-dir>
python3 synthdog_doc/scripts/freeze_pilot_eval.py \
  --sources <sources.json> --prompts <verified-task-prompts.json> \
  --runtime <new-runtime-dir> --out <new-JFS-contract> --report <local-summary.json>
```

## 可恢复状态

本轮持续状态、真实 rjob 名和证据在 `/data/synthdog-doc/pilot-20261128/PROGRESS.md`；运行日志/小摘要放 `/data`，大产物在 `/mnt/wangbin02-jfs/processed/synthdog_doc/pilot-20261128-v1/`。
先核对该状态文件、tmux、任务终态和产物，再重试，防止重复提交。
当前代码的 CPU 契约测试不能替代真实 GPU 冒烟、最终存点完整性和全量消费核对。未通过这些检查不得发布微调结论。

网页训练状态从同一个任务监视器的观测生成，通常每三分钟刷新，注明观测时间；超过五分钟的旧观测显式标记过期。训练步数到顶、平台退出和存点/数据消费验收分开显示，失败状态不被已有步数或验收文件遮盖。分数仍只从独立核验的评分记录发布。
