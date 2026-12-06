"""Display a dated, verified localization diagnostic apart from the ODB score matrix."""
import hashlib
import json

DOC = 'pilot_crop_recall_20261204.json'
SHA = 'b19f9eeb8217da91fe6901a8e2739145e3be40a6b5ec42f6d8c9add184a31375'
A_DOC = 'pilot_crop_recall_a_20261206.json'
A_SHA = '576f6cd48f08b40de652d858513bebdc74b5a5125a18af40b3f00b1ac1b5827e'
ARMS = [('original-v2', '未微调'), ('arm-a-v2', 'A · 真实五任务＋合成整页'), ('arm-b-v2', 'B · 仅合成整页'), ('arm-c-v2', 'C · 整页＋布局＋裁块')]


def crop_recall_table(docs, table):
    raw = (docs / DOC).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError('the published crop recall snapshot has changed')
    data = json.loads(raw)
    added = (docs / A_DOC).read_bytes()
    if hashlib.sha256(added).hexdigest() != A_SHA:
        raise ValueError('A crop report differs from the verified snapshot')
    arm_a = json.loads(added)
    if (arm_a['protocol'] != data['protocol'] or arm_a['datasets'] != data['datasets'] or
            set(arm_a['models']) != {'arm-a-v2'} or 'arm-a-v2' in data['models']):
        raise ValueError('A crop report uses a different protocol, population, or model')
    data['models'].update(arm_a['models'])
    rows, denoms = [], []

    def pct(v, key):
        return f"{100*v[key]/v['targets']:.2f}%"

    for ds, name in [('official', '原始 OmniDocBench'), ('synthetic', '多语言合成')]:
        counts = data['datasets'][ds]['gt_counts']
        n = [counts['eligible:'+k] for k in ('text_block', 'equation_isolated', 'table')]
        denoms.append(f'{name}：{n[0]:,} 个正文块、{n[1]:,} 个行间公式、{n[2]:,} 个表格')
        for arm, label in ARMS:
            task = data['models'][arm]['datasets'][ds]
            total = task['all']
            rows.append([name, label, f"{total['crops']:,}",
                         *(pct(task[k], 'matched50') for k in ('text','formula','table')),
                         pct(total, 'matched50'), pct(total, 'matched75')])
    return ('<details id="pilot-crop-recall"><summary>两阶段实际送去识别的裁块，找到了多少标注区域？</summary>'
            '<p>底座和三组最终权重；四组均按同一规则回放实际裁块。每页只比较同一识别任务的裁块和标注。两个框的交集占并集至少一半'
            '（IoU ≥ 0.50）才算命中；一个裁块最多命中一个标注。百分比是命中的标注数除以该类标注总数。</p>'
            + table(['评测集', '模型', '实际送识别的裁块数', '正文块 @0.50', '行间公式 @0.50', '表格 @0.50',
                     '三类合计 @0.50', '三类合计 @0.75'], rows, num_cols=tuple(range(2, 8)))
            + '<p class="note">' + '；'.join(denoms) + '。合计按区域数加权，正文块最多。'
            '裁块数包含标题、图注等其他送识别的内容；此处不计算查准率。将一个标注拆成多行也可能无法命中。'
            '它衡量这条流程找框的位置，不衡量识别出的文字是否正确；真实集未做这项框核对。'
            '本表是已有预测的补充分析，不计入微调的 18 项正式分数。</p></details>')
