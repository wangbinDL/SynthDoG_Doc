# 试点评测输出核对

`audit_pilot_saved_outputs.py` 用于解释一阶段和两阶段结果的差异：逐条核对冻结请求、实际裁块请求、
块识别输出与最终整页文件，按三套评测集统计输出覆盖情况。它读取已完成的预测，不调用模型或重新打分。

全量核对在挂载 JFS 的 worker 上执行。页面集合、提示词和图像路径须与冻结合同及原模型请求一致；
重复 JSON 字段、重复页面或裁块键、缺失裁块图像引用、遗漏识别结果、串分片、预测文件摘要变化
或逐页输出记账不一致都会报错。
输出只有计数、来源文件摘要和记录中的模型身份，不导出原图、原始答案或 GT。

## 2026-12-02 验证

先用已经完成的 B 组验证空裁块路径，再用同配置原模型验证非空裁块路径；两次均覆盖全部 5,514 页，
未新增预测或评分。B 验证的独立 CPU 任务与客户端均成功退出，实际 worker Python 3.10.12 能解析源码。
修复复核指出的重复字段与缺失图像引用检查后，全仓 303 项测试、Ruff，以及 B/原模型
两条真实保存结果的 CPU 验证均通过；修后报告经另一 worker 独立读回。

| 评测集 | 页面数 | 原模型产生裁块的页数 | 原模型实际裁块请求 | B 产生裁块的页数 | B 非空两阶段整页 |
|---|---:|---:|---:|---:|---:|
| 官方 OmniDocBench | 1,651 | 1,594 | 50,472 | 0 | 0 |
| 多语言合成 | 1,980 | 1,963 | 51,358 | 0 | 0 |
| 多语言真实 | 1,883 | 1,810 | 40,757 | 0 | 0 |

B 的全部 5,514 页布局原始响应非空，3,441 页与同页整页直出逐字相等，9 页布局输出截断；
这些计数还原了此前 B 结果报告中的观察。空拼页同时可能被标为截断，因此“空字符串”和
完成状态中的 `empty` 分别计数，不能互相替代。

裁块数和有裁块的页数只描述固定流程实际消费了什么，不能视为框的准确率、召回率或能力因果结论。
本工具核对的是完成记录中的模型身份，权重完整性仍由既有训练及推理验收负责。
请求相同指保存字段及图像路径相同；图像字节和历史裁图来源依赖既有冻结执行保证。
中间文件摘要标识本次读取的快照，工具没有重新计算布局到裁块、块识别到拼页的内容对应关系。
A/C 的辅助统计要等各自推理结束后获取，不把这两次验证当作 A/C 的结果。

## 执行

在 CPU worker 内运行，输出路径须不存在；参考模型和待查模型均须已有 `DONE.json`：

```bash
python3 synthdog_doc/scripts/audit_pilot_saved_outputs.py \
  --contract /mnt/wangbin02-jfs/processed/synthdog_doc/pilot-20261128-v1/eval_contract_v2 \
  --reference /mnt/wangbin02-jfs/processed/synthdog_doc/pilot-20261128-v1/eval_inference/original-v2 \
  --candidate /mnt/wangbin02-jfs/processed/synthdog_doc/pilot-20261128-v1/eval_inference/arm-c-v2 \
  --out /mnt/wangbin02-jfs/processed/synthdog_doc/pilot-20261128-v1/reports/C-saved-output-audit-v1.json
```

JFS 证据根为 `/mnt/wangbin02-jfs/processed/synthdog_doc/pilot-20261128-v1/reports/`：

- `B-saved-output-audit-20261202-v2.json`：SHA-256 `d48bf21bee77adc13568904778c856aca794c8bd05e588cb6adc563b2a8888cc`。
- `original-saved-output-audit-20261202-v2.json`：SHA-256 `0298a68ce0690a453c4893029509ae62c15b433ea131d6393ded39c10ac2bfe6`。

本地提交、终态、测试和复核记录位于 `/data/synthdog-doc/pilot-20261128/saved_output_audit_20261202_v1/`。
