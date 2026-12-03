"""Display existing paired gains against the 16K pilot baseline. Never run a scorer."""
import json
import math
import sys


ARMS = {'A_real_synth': 'arm-a-v2', 'B_synth': 'arm-b-v2', 'C_synth_elements': 'arm-c-v2'}
SPLITS = {
    'official1651': ('official', 1651, 'established_odb_document_filename_heuristic', 1262),
    'synthetic1980': ('synthetic', 1980, 'paired_page_resampling', 1980),
    'real1883': ('real', 1883, 'source_pdf_sha256_with_document_alias_resolution', 945),
}
# run_paired_batch.py wrote both identities into its comparisons-*.verified.json.
RUNTIME = '02876cc7c0e1ebf6638debea04c9bc367df28a08553174f3e4b0cfbc55548f8a'
ANALYSIS = '62f55d26e3112bbe40e53941ba6baae5a190695a1e48dee8c8c0edd2f9394372'
REAL_MANIFEST = '4b52811438733cd102bd39480956bde365e7da080463ef1e3f01ee50210f5d9c'


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def equal_score(a, b):
    return finite(a) and finite(b) and math.isclose(a, b, rel_tol=0, abs_tol=1e-9)


def paired_cell(report, label, split, stage, ref, candidate, delta):
    dataset, pages, method, clusters = SPLITS[split]
    sources = {'original-v2': ref['receipt_sha256'], label: candidate['receipt_sha256']}
    if (report['status'] != 'comparisons_verified' or report['label'] != label
            or report['dataset'] != dataset or report['runtime_sha256'] != RUNTIME
            or report['score_receipts'] != sources or ref['pages'] != pages or candidate['pages'] != pages):
        raise ValueError('comparison report does not identify the published score pair')
    result = report['results'][stage + '_vs_original']
    if (result['status'] != 'comparison_verified' or result['comparison_kind'] != 'model_at_fixed_stage'
            or result['dataset'] != dataset or result['code_sha256'] != ANALYSIS
            or not equal_score(result['overall_delta'], delta)):
        raise ValueError('wrong comparison kind, dataset, analysis or difference')
    ok_counts = []
    for key, score in [('reference', ref), ('candidate', candidate)]:
        side = result[key]
        counts = score['prediction_status_counts']
        if (side['stage'] != stage or score['stage'] != stage
                or not score['receipt_sha256'] or side['report_sha256'] != score['receipt_sha256']
                or not score['checkpoint_sha256'] or side['subject']['sha256'] != score['checkpoint_sha256']
                or not equal_score(side['overall'], score['overall'])
                or result[key + '_status_counts'] != counts or not set(counts) <= {'ok', 'empty', 'truncated'}
                or any(type(v) is not int or v < 0 for v in counts.values()) or sum(counts.values()) != pages):
            raise ValueError('stage, checkpoint or scoring population differs')
        ok_counts.append(counts.get('ok', 0))
    boot = result['bootstrap']
    draws, valid, missing = boot['draws'], boot['valid_draws'], boot['draws_missing_a_component']
    if (draws != 10000 or boot['seed'] != 42 or boot['clusters'] != clusters
            or result['clustering']['method'] != method
            or (dataset == 'real' and result['clustering']['manifest_sha256'] != REAL_MANIFEST)
            or type(valid) is not int or type(missing) is not int or not 0 <= valid <= draws
            or valid + missing != draws):
        raise ValueError('unexpected resampling population')
    ci = boot['ci95']
    if (ci is None) != (valid < .95 * draws) or (ci is not None and (
            not isinstance(ci, list) or len(ci) != 2 or not all(finite(v) for v in ci)
            or not -100 <= ci[0] <= ci[1] <= 100)):
        raise ValueError('invalid paired interval')
    normal = result['both_finished_nonempty']
    n, part, subdelta = normal['pages'], normal['metric_pages'], normal['overall_delta']
    denoms = ref['metric_page_counts']
    if (type(n) is not int or not max(0, sum(ok_counts) - pages) <= n <= min(ok_counts)
            or denoms != candidate['metric_page_counts']
            or set(part) != {'text_edit', 'formula_cdm', 'table_teds'} or set(part) != set(denoms)
            or any(type(v) is not int or not 0 <= v <= min(n, denoms[k]) for k, v in part.items())
            or (subdelta is None) != (min(part.values()) == 0)
            or (subdelta is not None and (not finite(subdelta) or not -100 <= subdelta <= 100))):
        raise ValueError('invalid common normal-page population')
    flag = ' †' if ref.get('healthy') is False or candidate.get('healthy') is False else ''
    interval = f'[{ci[0]:+.2f}, {ci[1]:+.2f}]' if ci is not None else '区间不可用'
    subset = f'{subdelta:+.2f}' if subdelta is not None else '不可计算'
    return f'{delta:+.2f}{flag} {interval}<br><span class="note">共同正常非空 {n:,} 页：{subset}</span>'


def baseline_effects_table(pilot, eval_dir, table, pilot_delta, stages):
    """Only read small, locally published comparison receipts; missing A stays pending."""
    runs = {r.get('arm'): r.get('stages', {}) for r in pilot.get('runs', [])}
    rows = []
    for arm, label in ARMS.items():
        cells = {stage: [] for stage in stages}
        for split, (dataset, *_) in SPLITS.items():
            path = eval_dir / label / f'comparisons-{dataset}.verified.json'
            report = None
            for stage in stages:
                ref = pilot.get('baselines', {}).get(stage, {}).get('results', {}).get(split, {})
                candidate = runs.get(arm, {}).get(stage, {}).get('results', {}).get(split, {})
                delta = pilot_delta(candidate, ref)
                value = '待比较'
                if delta is None and ref.get('status') == candidate.get('status') == 'verified':
                    value = '待核验'
                if delta is not None:
                    try:
                        if report is None:
                            report = json.loads(path.read_bytes())
                        value = paired_cell(report, label, split, stage, ref, candidate, delta)
                    except FileNotFoundError:
                        pass  # Scoring can be published before the paired job finishes.
                    except (ValueError, KeyError, TypeError, OSError) as exc:
                        print(f'Unverified baseline comparison: {label}/{split}/{stage}: {exc}', file=sys.stderr)
                        value = '待核验'
                cells[stage].append(value)
        rows.extend([[arm[0] + ' 组', title, *cells[stage]] for stage, title in stages.items()])
    return ('<details id="pilot-vs-original"><summary>微调比原模型提高了多少？查看分差与 95% 配对区间</summary>'
            + table(['配方', '预测方式', '官方 OmniDocBench', '多语言合成', '多语言真实'], rows, num_cols=(2, 3, 4))
            + '<p class="note">每格是微调分减同种预测方式的 16K 原模型分；正值表示提高。'
              '区间只反映评测样本波动：真实集按源 PDF、官方集按文档文件名分组、合成集按页重抽样。'
              '各组训练量不同，只有一个训练种子，未作多重比较校正；合成区间未计共享模板和内容包的相关性。'
              '每格第二行只在两模型都正常结束且非空的页面上重算；缺少任一评分分项时不可计算。'
              '两边的输出共同决定这个子集，不能据此拆分分差的成因。'
              '† 表示至少一方打分有回退或降级。比较 B 与 C 请看下方的配方直接对照。</p></details>')
