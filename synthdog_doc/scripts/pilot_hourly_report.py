"""Archive observed pilot progress once an hour, called by the existing publisher."""
import argparse
import ast
import datetime as dt
import fcntl
import hashlib
import html
import json
import math
import os
import re
import subprocess
from pathlib import Path

from pilot_hourly_pairs import ARMS as PAIR_ARMS
from pilot_hourly_pairs import SPLITS, STAGES, add_recipe_comparisons, audit_scores
from pilot_live_progress import ARMS, accepted, display_time, failed, latest_attempt, project_progress

LOCAL = dt.timezone(dt.timedelta(hours=8))
REPORT_VERSION = 13
RECIPES = {
    'A_real_synth': ('A：真实五任务 + 合成整页', 5197824, 20304),
    'B_synth': ('B：仅合成整页', 204288, 798),
    'C_synth_elements': ('C：合成整页 + 布局 + 裁块', 2001152, 7817),
}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def lookup_missing_job(job):
    """Get one named job; only its exact NotFound response proves it was collected."""
    if not re.fullmatch(r'ws-[a-z0-9-]{1,60}', job):
        return None
    try:
        result = subprocess.run(['brainctl', 'get', 'rjob', job, '-n', 'shai-core', '-o', 'name'],
                                capture_output=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    expected = f'Error from server (NotFound): rjobs.rjob.brainpp.cn "{job}" not found'.encode()
    if result.returncode != 1 or result.stdout or result.stderr not in (expected, expected + b'\n'):
        return None
    return {'job': job, 'namespace': 'shai-core', 'result': 'NotFound',
            'observed_at': dt.datetime.now(dt.timezone.utc).isoformat(),
            'stderr_sha256': hashlib.sha256(result.stderr).hexdigest()}


def retained_success(snapshot, config, ledger, now, lookup_missing=None):
    """Read-only reporting projection; never change watcher state or launch gates."""
    projected = json.loads(json.dumps(snapshot))
    evidence = {}
    observed = dt.datetime.fromisoformat(snapshot['observed_at'].replace('Z', '+00:00'))
    if not -60 <= (now - observed).total_seconds() <= 300:
        return projected, evidence
    error = snapshot.get('platform_query_error') or {}
    # The watcher stores TimeoutExpired / JSONDecodeError as a plain string.
    # Only a structured, exact NotFound response can use retained success.
    if not isinstance(error, dict) or not isinstance(error.get('stderr', ''), str):
        return projected, evidence
    stderr = error.get('stderr', '')
    lines = stderr.splitlines()
    pattern = r'Error from server \(NotFound\): rjobs\.rjob\.brainpp\.cn "(ws-[a-z0-9-]+)" not found'
    if lines and len(stderr) == 3000 and not re.fullmatch(pattern, lines[0]):
        # The existing watcher stores stderr[-3000:], which can cut its first
        # NotFound line. Only the physical first line can be clipped; do not
        # discard blank lines before checking its exact standard-response suffix.
        # The fragment itself never proves that its job is absent: each retained
        # job must still have a separate, complete NotFound line below it.
        fragment = re.search(r'"(ws-[a-z0-9-]+)" not found$', lines[0])
        if fragment:
            complete = ('Error from server (NotFound): rjobs.rjob.brainpp.cn '
                        f'"{fragment[1]}" not found')
            if len(lines[0]) < len(complete) and complete.endswith(lines[0]):
                lines = lines[1:]
    lines = [line.strip() for line in lines if line.strip()]
    matches = [re.fullmatch(pattern, line) for line in lines]
    if not error.get('returncode') or not lines or not all(matches):
        return projected, evidence
    missing = {match[1] for match in matches}
    for name, task in projected['tasks'].items():
        job = task.get('rjob')
        if (task.get('platform') is not None or not isinstance(job, str)
                or not re.fullmatch(r'ws-[a-z0-9-]{1,60}', job)):
            continue
        # The 3,000-character tail can omit *all* of a name. The absence
        # of a line is not evidence. Limit point queries to the latest
        # train/accept/eval attempt per arm with a verified terminal record.
        if job not in missing and (
                not lookup_missing or len(stderr) != 3000 or task.get('tmux_alive')
                or latest_attempt(projected['tasks'], name.split('_retry')[0]) is not task):
            continue
        record = verified_terminal_record(name, task, config, ledger)
        if record:
            if job not in missing:
                observation = lookup_missing(job)
                if not observation:
                    continue
                record['evidence']['direct_not_found'] = observation
            task['platform'] = record['terminal']
            evidence[name] = record['evidence']
    return projected, evidence


def verified_terminal_record(name, task, config, ledger):
    """Validate one historical record; this function never promotes live state."""
    roles = {'train': 'training', 'accept': 'acceptance', 'eval': 'inference'}
    match = re.fullmatch(r'(train|accept|eval)_arm_([abc])(?:_retry[1-9][0-9]*)?', name)
    job = task.get('rjob')
    if not match or not job or failed(task):
        return None
    path = ledger / (job + '.json')
    try:
        raw = path.read_bytes()
        record = json.loads(raw)
        bindings = [config.get(section, {})[name] for section in ('actions', 'watched')
                    if name in config.get(section, {})]
        # The expected topology comes from the submitted task definition, never
        # from the success record that this function is meant to validate.
        if len(bindings) != 1:
            return None
        binding = bindings[0]
        replicas = binding.get('expected_replicas', 1)
        if type(replicas) is not int or replicas < 1:
            return None
        fields = ('client_log', 'client_exit', 'business_exit', 'completion')
        expected = {binding[key] for key in fields if key in binding}
        terminal = record['terminal']
        worker = terminal['taskStatuses']['worker']
        if (record['schema'] != 1 or record['status'] != 'successful_terminal_preserved' or
                record['job'] != job or not record['uid'] or record['task_name'] != name or
                record['label'] != f'arm-{match[2]}-v2' or record['role'] != roles[match[1]] or
                type(record['replicas_requested']) is not int or
                record['replicas_requested'] != replicas or terminal['phase'] != 'Succeeded' or
                not terminal['finishTime'] or type(worker.get('succeeded')) is not int or
                worker['succeeded'] != replicas or
                any(worker.get(k, 0) for k in ('active', 'pending', 'starting', 'failed', 'stopped')) or
                not {'client_log', 'client_exit'} <= binding.keys() or
                expected != set(record['bound_files'])):
            return None
        if any(file_sha(p) != digest for hashes in (record['bound_files'], record['source_files'])
               for p, digest in hashes.items()):
            return None
        if any(Path(binding[k]).read_text().strip() != '0' or str(task.get(k)) != '0'
               for k in ('client_exit', 'business_exit') if k in binding):
            return None
        jobs = set()
        with Path(binding['client_log']).open(errors='replace') as stream:
            for line in stream:
                jobs.update(re.findall(r'\brjob=(?:shai-core/)?(ws-[a-z0-9-]+)', line))
        if jobs != {job}:
            return None
        completion_sha256 = record['bound_files'].get(binding.get('completion'))
        if match[1] != 'train':
            content = Path(binding['completion']).read_bytes()
            if hashlib.sha256(content).hexdigest() != completion_sha256:
                return None
            completion = json.loads(content)
            status = {'accept': 'training_accepted', 'eval': 'inference_complete'}[match[1]]
            if (task.get('completion_path') != binding['completion'] or
                    task.get('artifact_status') != status or completion.get('status') != status):
                return None
        return {'terminal': terminal,
                'completion_sha256': completion_sha256,
                'evidence': {
            'job': job, 'uid': record['uid'], 'ledger': str(path),
            'ledger_sha256': hashlib.sha256(raw).hexdigest(),
            'completion_sha256': completion_sha256}}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        # Missing, changed or partial evidence cannot promote a task to complete.
        return None


def elapsed_seconds(value):
    if not isinstance(value, str) or not re.fullmatch(r'(?:\d+[dhms]\s*)+', value):
        return None
    return sum(int(n) * {'d': 86400, 'h': 3600, 'm': 60, 's': 1}[u]
               for n, u in re.findall(r'(\d+)([dhms])', value))


def read_log(path):
    """Read a bounded snapshot; logs and paths remain outside the public report."""
    try:
        with path.open('rb') as stream:
            stat = os.fstat(stream.fileno())
            start = max(0, stat.st_size - 4 * 1024 * 1024)
            stream.seek(start)
            raw = stream.read(stat.st_size - start)
        return {'text': raw.decode(errors='replace'), 'mtime': stat.st_mtime,
                'tail_sha256': hashlib.sha256(raw).hexdigest(), 'bytes_read': len(raw)}
    except FileNotFoundError:
        return {}


def speed_window(log, steps, now):
    """Measure wall time through the observed step, including any saves in the window."""
    if not log or not -60 <= now.timestamp() - log['mtime'] <= 300:
        return None
    end, total = steps
    if not 20 < end < total:
        return None
    span = 2000 if end > 2000 else 20
    first = end - span
    records = []
    for line in log['text'].replace('\r', '\n').splitlines():
        if not line.startswith("{'loss':"):
            continue
        try:
            row = ast.literal_eval(line)
            step, budget = map(int, row['global_step/max_steps'].split('/'))
            if not first <= step <= end:
                continue
            elapsed = elapsed_seconds(row['elapsed_time'])
            finite = all(math.isfinite(float(row[k])) for k in ('loss', 'grad_norm'))
        except (ValueError, KeyError, TypeError, SyntaxError):
            continue
        if (budget != total or step != first + len(records) or not finite or elapsed is None
                or (records and elapsed <= records[-1])):
            return None
        records.append(elapsed)
    if len(records) != span + 1:
        return None
    duration = records[-1] - records[0]
    return {'first_step': first, 'last_step': end, 'elapsed_seconds': duration,
            'seconds_per_step': duration / span,
            'remaining_compute_seconds': (total - end) * duration / span}


def receipt_matches_training(train, receipt, arm):
    return (receipt.get('status') == 'training_accepted' and receipt.get('arm') == arm and
            bool(train.get('run_dir')) and receipt.get('run_dir') == train['run_dir'] and
            bool(train.get('rjob')) and receipt.get('terminal_record', {}).get('rjob') == train['rjob'])


def training_accepted(train, acceptance, receipt, arm):
    return (not failed(train) and not failed(acceptance) and
            (train.get('platform') or {}).get('phase') == 'Succeeded' and
            str(train.get('client_exit')) == '0' and
            accepted(acceptance, 'training_accepted') and
            (acceptance.get('platform') or {}).get('phase') == 'Succeeded' and
            receipt_matches_training(train, receipt, arm))


def historical_acceptance_matches(snapshot, letter, record):
    """A display hint must still name the latest train and acceptance attempts."""
    train = latest_attempt(snapshot['tasks'], 'train_arm_' + letter)
    acceptance = latest_attempt(snapshot['tasks'], 'accept_arm_' + letter)
    train_name = next((key for key, task in snapshot['tasks'].items() if task is train), None)
    name = next((key for key, task in snapshot['tasks'].items() if task is acceptance), None)
    phases = [(task.get('platform') or {}).get('phase') for task in (train, acceptance)]
    return (bool(record) and None in phases and
            all(phase in (None, 'Succeeded') for phase in phases) and
            not failed(train) and not failed(acceptance) and
            str(train.get('client_exit')) == '0' and accepted(acceptance, 'training_accepted') and
            bool(train.get('rjob')) and record.get('train_job') == train['rjob'] and
            bool(train.get('run_dir')) and record.get('train_run_dir') == train['run_dir'] and
            bool(train_name) and record.get('train_task_name') == train_name and
            bool(name) and record.get('accept_task_name') == name and
            bool(acceptance.get('rjob')) and record.get('job') == acceptance['rjob'] and
            bool(acceptance.get('completion_path')) and
            record.get('completion_path') == acceptance['completion_path'])


def recorded_acceptances(snapshot, config, ledger):
    """Keep a historical display hint, without declaring unknown jobs successful."""
    evidence = {}
    for arm, letter in ARMS.items():
        train = latest_attempt(snapshot['tasks'], 'train_arm_' + letter)
        acceptance = latest_attempt(snapshot['tasks'], 'accept_arm_' + letter)
        phases = [(task.get('platform') or {}).get('phase') for task in (train, acceptance)]
        if (None not in phases or any(phase not in (None, 'Succeeded') for phase in phases) or
                failed(train) or failed(acceptance) or str(train.get('client_exit')) != '0' or
                not accepted(acceptance, 'training_accepted')):
            continue
        name = next(name for name, task in snapshot['tasks'].items() if task is acceptance)
        record = verified_terminal_record(name, acceptance, config, ledger)
        if not record:
            continue
        try:
            # Check the identity in the same byte string whose digest the ledger binds.
            content = Path(acceptance['completion_path']).read_bytes()
            if hashlib.sha256(content).hexdigest() != record['completion_sha256']:
                continue
            if not receipt_matches_training(train, json.loads(content), arm):
                continue
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        train_name = next(name for name, task in snapshot['tasks'].items() if task is train)
        evidence[arm] = {**record['evidence'], 'train_job': train['rjob'],
                         'train_task_name': train_name,
                         'train_run_dir': train['run_dir'], 'accept_task_name': name,
                         'completion_path': acceptance['completion_path'],
                         'completion_sha256': record['completion_sha256']}
    return evidence


def published_score_rows(scores):
    """Show only values bound by audit_scores to the publication and its original score files."""
    rows = []
    titles = {'official1651': '原始 OmniDocBench', 'synthetic1980': '多语言合成', 'real1883': '多语言真实'}
    for split, (_, pages) in SPLITS.items():
        groups, measured = [], False
        for group, label in (('original', '原模型'), ('A', 'A'), ('B', 'B'), ('C', 'C')):
            pair = []
            for stage in STAGES:
                cell = scores.get(group, {}).get((stage, split))
                if cell is None:
                    pair.append('—')
                else:
                    pair.append(f"{cell['overall']:.2f}" + ('' if cell['healthy'] else '†'))
                    measured = True
            groups.append(label + ' ' + ' / '.join(pair))
        if measured:
            rows.append([f'{titles[split]}（{pages:,} 页）', '；'.join(groups)])
    return rows


def make_report(snapshot, pilot, logs, now, acceptance_receipts=None, history_evidence=None, score_audit=None):
    acceptance_receipts = acceptance_receipts or {}
    history_evidence = history_evidence or {}
    # Hide unbound acceptance assertions before projecting the human-facing status.
    projected = json.loads(json.dumps(snapshot))
    qualified = {}
    for arm, letter in ARMS.items():
        train = latest_attempt(projected['tasks'], 'train_arm_' + letter)
        acceptance = latest_attempt(projected['tasks'], 'accept_arm_' + letter)
        qualified[arm] = training_accepted(train, acceptance, acceptance_receipts.get(letter, {}), arm)
        if not qualified[arm]:
            acceptance['artifact_status'] = None
            # An unaccepted new training attempt cannot inherit an older evaluation.
            latest_attempt(projected['tasks'], 'eval_arm_' + letter).clear()
    progress = project_progress(projected, now)
    completed, running, remaining = [], [], []
    windows = {}
    if pilot.get('schema_version') == 2:
        scores = (score_audit or {}).get('scores', {})
        baseline_count = len(scores.get('original', {}))
        model_scores = {name: len(scores.get(key, {})) for key, (name, _) in PAIR_ARMS.items()}
    else:
        baseline_count = sum(score.get('status') == 'verified'
                             for stage in pilot.get('baselines', {}).values()
                             for score in stage.get('results', {}).values())
        model_scores = {run['arm']: sum(score.get('status') == 'verified'
                                       for stage in run.get('stages', {}).values()
                                       for score in stage.get('results', {}).values())
                        for run in pilot.get('runs', [])}
    score_count = sum(model_scores.values())
    completed.append(['原模型同配置基线', f'{baseline_count} / 6 项已核验发布'])
    for arm, letter in ARMS.items():
        label, instances, budget = RECIPES[arm]
        train = latest_attempt(snapshot['tasks'], 'train_arm_' + letter)
        acceptance = latest_attempt(snapshot['tasks'], 'accept_arm_' + letter)
        evaluation = latest_attempt(snapshot['tasks'], 'eval_arm_' + letter)
        phase = (train.get('platform') or {}).get('phase')
        trained = qualified[arm]
        steps = train.get('training_steps')
        status = progress['arms'][arm]
        matching_history = not trained and historical_acceptance_matches(
            snapshot, letter, history_evidence.get(arm))
        historical = matching_history and not failed(evaluation)
        if historical:
            status = '已有与本次训练匹配的验收记录；平台终态本次未取到，待核对'
            if (evaluation.get('platform') or {}).get('phase') == 'Running':
                shards = evaluation.get('progress') or {}
                complete = sum(value.get('stage') == 'complete' for value in shards.values())
                status = f'评测推理中；完成 {complete} / 8 个分片；' + status
            if progress['stale']:
                status = '状态观测已过期；上次：' + status
        elif matching_history and failed(evaluation):
            status = '评测推理任务未成功，正在核查'
            if progress['stale']:
                status = '状态观测已过期；上次：' + status
        eta = '未取到可靠耗时依据'
        if trained:
            completed.append([label + '训练', f'{budget:,} 步；存点与数据消费验收通过'])
        if (not progress['stale'] and not failed(train) and phase == 'Running' and
                steps and steps[1] == budget):
            rate = speed_window(logs.get(letter), steps, now)
            if rate:
                observed = aware_time(snapshot['observed_at'])
                finish = (observed + dt.timedelta(seconds=rate['remaining_compute_seconds'])).astimezone(LOCAL)
                windows[letter] = dict(rate, projected_training_finish=finish.isoformat(timespec='minutes'))
                hours = rate['remaining_compute_seconds'] / 3600
                span = rate['last_step'] - rate['first_step']
                eta = (f"约 {finish:%m-%d %H:%M}（北京时间）走完训练，距观测约 {hours:.1f} 小时；"
                       f"最近 {span:,} 步平均 {rate['seconds_per_step']:.2f} 秒/步")
            status += f'（{steps[0] / budget:.1%}）'
        count = model_scores.get(arm, 0)
        if count:
            completed.append([label + '评测', f'{count} / 6 项已核验发布'])
        evaluation_complete = (trained and accepted(evaluation, 'inference_complete') and
                               (evaluation.get('platform') or {}).get('phase') == 'Succeeded' and
                               not failed(evaluation))
        if count < 6 or not evaluation_complete:
            running.append([label, status, eta])
        if count < 6:
            prerequisite = '已验收模型的推理与评分' if trained else '本组训练完成及存点、数据消费验收'
            if historical:
                prerequisite = '已有本次训练验收记录，待平台终态核对后确认推理与评分状态'
            remaining.append([label + f'剩余 {6 - count} 项评分', prerequisite, '开跑后按实际进度更新'])
    if not running:
        running = [['无', '三组分数已核验发布', '—']]
    if not remaining:
        remaining = [['三组配方分析与交付核验', '完整18项分数与配对结果', '由主会话完成结论核查']]
    return {'generated_at': now.astimezone(LOCAL).isoformat(),
            'observed_at': progress['observed_at'], 'stale': progress['stale'],
            'verified_finetuned_scores': score_count,
            'completed': completed, 'running': running, 'remaining': remaining,
            'score_rows': published_score_rows(score_audit['scores']) if score_audit else [],
            'rate_windows': windows,
            'notes': [
                '这是定时保存的观测快照；当前状态请看评测主页的最新观测时间。',
                '预计时间只到训练步数走完，按本组连续训练日志推算，含窗口内实际发生的保存耗时；最终保存、验收、排队和评测另计。',
                '训练步数、最终模型验收和评测分数分别记录；训练损失不代表评测增益。',
                '本轮是单种子、不同训练量的数据配方比较；只和同配置的原模型基线比较。',
            ]}


def render(report, previous=None):
    score_rows = report.get('score_rows', [])
    sections = [('已完成', ['任务', '结果'], report['completed'] + score_rows),
                ('进行中', ['任务', '当前进度', '预计完成时间'], report['running']),
                ('剩余', ['任务', '前置条件', '预计耗时'], report['remaining'])]
    final = bool(report.get('final_document_sha256'))
    title = 'Qwen3.5-4B 试点已完成' if final else 'Qwen3.5-4B 试点小时进度'
    intro = (f"观测时间：{display_time(report['observed_at'])}；生成时间：{display_time(report['generated_at'])}。"
             f"微调评分已核验 {report['verified_finetuned_scores']} / 18 项。")
    if 'verified_recipe_comparisons' in report:
        intro += f" 配方之间的配对比较另计，已核验 {report['verified_recipe_comparisons']} / 18 项。"
    if report['stale']:
        intro += ' 状态观测已过期，以下保留上次观测，不作当前运行判断。'
    if score_rows:
        intro += (' 分数依次为整页直出 / 预测布局后逐块识别，同配置原模型单列。'
                  '— 表示该项尚无可核验分数，† 表示评分有匹配回退或指标降级。')
    body = '<h1>' + title + '</h1><p>' + html.escape(intro) + '</p>'
    body += '<p><a href="../benchmark.html#pilot-compare">返回评测主页</a>'
    if final:
        body += ' · <a href="final-comparison.html">最终成绩单与配方差值</a> · <a href="model-comparison.html#examples">同页模型实例</a>'
    if previous:
        body += ' · <a href="' + html.escape(previous, quote=True) + '">上一份小时快照</a>'
    body += '</p>'
    markdown = '# ' + title + '\n\n' + intro + '\n'
    if final:
        markdown += '\n[最终成绩单与配方差值](final-comparison.html) · [同页模型实例](model-comparison.html#examples)\n'
    for name, headers, rows in sections:
        body += '<h2>' + name + '</h2><div class="scroll"><table><tr>'
        body += ''.join('<th>' + html.escape(x) + '</th>' for x in headers) + '</tr>'
        markdown += '\n## ' + name + '\n\n| ' + ' | '.join(headers) + ' |\n'
        markdown += '| ' + ' | '.join('---' for _ in headers) + ' |\n'
        for row in rows:
            body += '<tr>' + ''.join('<td>' + html.escape(str(x)) + '</td>' for x in row) + '</tr>'
            markdown += '| ' + ' | '.join(str(x).replace('|', '\\|').replace('\n', ' ') for x in row) + ' |\n'
        body += '</table></div>'
    for note in report['notes']:
        body += '<p>' + html.escape(note) + '</p>'
        markdown += '\n' + note + '\n'
    page = '''<!doctype html><html lang="zh-CN" data-theme="light"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>试点小时进度</title>
<script>var t=localStorage.getItem('portal-theme-light-v1')||'light';document.documentElement.dataset.theme=t==='dark'?'dark':'light';</script>
<style>:root,:root[data-theme="light"]{--bg:#f6f8fc;--fg:#172033;--panel:#fff;--line:#dce3ef;--link:#1d4ed8}
:root[data-theme="dark"]{--bg:#111827;--fg:#e5e7eb;--panel:#1f2937;--line:#475569;--link:#93c5fd}
body{background:var(--bg);color:var(--fg);font:16px/1.65 system-ui,sans-serif;margin:0 auto;padding:32px;max-width:1180px}
a{color:var(--link)}h1{font-size:28px}h2{font-size:21px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:var(--panel)}
th,td{border:1px solid var(--line);padding:12px;text-align:left;vertical-align:top}button{float:right;padding:8px;background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:6px}
</style></head><body><button type="button" onclick="var t=document.documentElement.dataset.theme==='light'?'dark':'light';document.documentElement.dataset.theme=t;localStorage.setItem('portal-theme-light-v1',t)">切换明暗</button>'''
    return page + body + '</body></html>\n', markdown


def atomic_write(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def aware_time(value):
    stamp = dt.datetime.fromisoformat(value.replace('Z', '+00:00'))
    if stamp.utcoffset() is None:
        raise ValueError('timestamp lacks timezone')
    return stamp


def add_official_reference(root, report, now):
    """Optionally report an external reference model, independently of the 18 pilot cells."""
    registration = root / 'official_benchmark_watch.json'
    if not registration.is_file():
        return {}
    evidence = {}

    def load(path):
        raw = path.read_bytes()
        evidence[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def verify_terminal(folder, stage, product, identity):
        terminal = load(folder / f'{stage}_terminal.json')
        if (terminal['phase'] != 'Succeeded' or terminal['product_sha256'] != evidence[str(product)]
                or any(not identity[k] or terminal[k] != identity[k] for k in ('name', 'uid', 'replica', 'replica_uid'))):
            raise ValueError('reference terminal result belongs to a different attempt')

    label = '参考模型 · 官方 OmniDocBench（另计）'
    try:
        reg = load(registration)
        if not re.fullmatch(r'[A-Za-z0-9_-]+', reg['directory']):
            raise ValueError('invalid reference directory')
        folder = root / reg['directory']
        contract = load(folder / 'contract.json')
        pin = evidence[str(folder / 'contract.json')]
        identity = folder / 'infer_identity.json'
        infer_identity = load(identity)
        if (pin != reg['contract_sha256'] or contract['model'] != reg['model']
                or contract['pages'] != 1651 or evidence[str(identity)] != reg['infer_identity_sha256']):
            raise ValueError('different reference contract')
        label = f"参考模型 · {reg['display']} 官方 OmniDocBench（另计）"
        exits = set()
        for stage in ('infer', 'score'):
            for kind in ('client', 'business'):
                path = folder / f'{stage}.{kind}_exit'
                if not path.exists():
                    continue
                raw = path.read_bytes()
                evidence[str(path)] = hashlib.sha256(raw).hexdigest()
                if raw != b'0\n':
                    report['remaining'].append([label, '当前尝试未成功；保留已有结果，等待核查', '待定'])
                    return evidence
                exits.add((stage, kind))
        observation = load(folder / 'inference_progress.json')
        n = observation['processed']
        counts = observation['status_counts']
        when = aware_time(observation['observed_at'])
        lag = (now - when).total_seconds()
        if (observation['contract_sha256'] != pin or observation['model'] != reg['model']
                or not reg['infer_worker_host'] or observation['worker_host'] != reg['infer_worker_host']
                or when < aware_time(reg['infer_started_at'])
                or observation['expected'] != 1651 or type(n) is not int or not 0 <= n <= 1651
                or not isinstance(counts, dict) or not counts.keys() <= {'ok', 'empty', 'truncated', 'refused', 'error'}
                or any(type(v) is not int or v < 0 for v in counts.values())
                or sum(counts.values()) != n or lag < -60):
            raise ValueError('unverified reference progress')
        full = observation['phase'] == 'full_inference_complete' and n == 1651
        published = folder / 'published.json'
        if published.exists():
            if not full or len(exits) != 4:
                raise ValueError('published score has no current successful attempt')
            source = folder / 'inference_complete.json'
            raw = load(source)
            verify_terminal(folder, 'infer', source, infer_identity)
            receipt = load(published)
            score_path = folder / 'score_complete.json'
            score = load(score_path)
            verify_terminal(folder, 'score', score_path, load(folder / 'score_identity.json'))
            table = load(root.parent / 'bench/runs/official1651/report.json')
            row = table['models'][reg['model']]
            values = score['models']
            digest = evidence[str(score_path)]
            if (any(raw.get(k) != v for k, v in observation.items())
                    or not re.fullmatch(r'[a-f0-9]{64}', raw['raw_sha256']) or score['raw_sha256'] != raw['raw_sha256']
                    or receipt['status'] != 'verified_published' or receipt['http_status'] != 200
                    or score['status'] != 'verified' or score['contract_sha256'] != pin
                    or score['gt_sha256'] != contract['gt_sha256'] or table['provenance']['gt_sha256'] != score['gt_sha256']
                    or receipt['summary_sha256'] != digest or row['verification']['sha256'] != digest
                    or not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], dict)
                    or any(row.get(k) != v for k, v in values[0].items())
                    or values[0]['status'] != 'score_verified' or values[0]['name'] != reg['model']
                    or values[0]['pages'] != 1651 or type(values[0]['healthy']) is not bool
                    or type(values[0]['overall']) not in (int, float) or not 0 <= values[0]['overall'] <= 100):
                raise ValueError('reference score not bound to publication')
            cells = receipt['cells']
            shown = f"{row['overall']:.2f}" + ('' if row['healthy'] else ' †')
            if not isinstance(cells, list) or len(cells) != 5 or cells[0] != reg['display'] or cells[2] != shown:
                raise ValueError('public official result differs from the verified score')
            mark = '' if row['healthy'] else ' †（评分回退或降级）'
            report['completed'].append([label, f"1,651 页综合分 {row['overall']:.2f}{mark}，已发布"])
            return evidence
        stamp = display_time(when.isoformat())
        if observation['phase'] in ('service_error_stopped', 'canary_not_qualified'):
            report['remaining'].append([label, f'{stamp}预测停止，已记录 {n:,} 页；等待核查', '待定'])
            return evidence
        elif full:
            desc = '1,651 页已返回，评分尚未核验发布'
        elif observation['phase'] in ('preflight_passed', 'canary_passed', 'predicting'):
            desc = (f"{stamp}已记录 {n:,} / 1,651 页；正常 {counts.get('ok', 0):,}，"
                    f"截断 {counts.get('truncated', 0):,}，失败、空或拒答 {n - counts.get('ok', 0) - counts.get('truncated', 0):,}")
            if lag > 900:
                report['remaining'].append([label, desc + '；记录超过 15 分钟，当前进度待核对', '待定'])
                return evidence
        else:
            raise ValueError('unknown reference phase')
        report['running'] = [r for r in report['running'] if r[0] != '无']
        report['running'].append([label, desc, '网关耗时及评分排队另计'])
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        report['remaining'].append([label, '未取得一致的进度或评分记录', '待定'])
    return evidence


def exposure_training_identity(folder, train, observed):
    """Bind a live sample or an already verified successful terminal to the same training."""
    if (train.get('platform') or {}).get('phase') == 'Running':
        raw = (folder / 'platform.latest.json').read_bytes()
        capture = json.loads(raw)
        job = capture['job']
        if (capture['returncode'] != 0 or not -60 <= observed.timestamp() - capture['epoch'] <= 300
                or job['metadata']['name'] != train['rjob'] or job['status']['phase'] != 'Running'):
            raise ValueError('no current matching cluster observation')
        return job['metadata']['uid'], hashlib.sha256(raw).hexdigest()
    check = json.loads((folder / 'platform_terminal_verified.json').read_bytes())
    raw = (folder / 'terminal.json').read_bytes()
    terminal = json.loads(raw)
    worker = terminal['status']['taskStatuses']['worker']
    digest = hashlib.sha256(raw).hexdigest()
    if (check['status'] != 'diagnostic_platform_success_released' or check['terminal_sha256'] != digest
            or check['world_size'] != 16 or check['client_gone'] is not True
            or terminal['status']['phase'] != 'Succeeded' or worker.get('succeeded') != 2
            or any(worker.get(k, 0) for k in ('active', 'pending', 'starting', 'failed', 'stopped'))
            or terminal['client_exit'] != 0 or str(train.get('client_exit')) != '0'
            or check['rjob'] != train['rjob'] or terminal['rjob'] != train['rjob']
            or check['uid'] != terminal['uid'] or terminal['run_dir'] != train['run_dir']
            or not aware_time(terminal['observed_at']) <= aware_time(check['at']) <= observed):
        raise ValueError('no matching verified successful terminal')
    return terminal['uid'], digest


def verified_page_exposure(root, pin, train, observed_at):
    """Return a dated input measurement for this training attempt, or no measurement."""
    phase = (train.get('platform') or {}).get('phase')
    if not pin or phase not in ('Running', 'Succeeded') or failed(train):
        return None

    def read_pinned(folder, name, digest):
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('input audit changed')
        return json.loads(raw)

    try:
        # The published registration holds only pins. Never infer a page count from the
        # latest step or trust a note left over from a previous training attempt.
        if not all(re.fullmatch(r'[A-Za-z0-9_-]+', pin[k]) for k in ('directory', 'training_directory')):
            return None
        folder = (root / pin['directory']).resolve()
        training = (root / pin['training_directory']).resolve()
        if (folder.parent != root.resolve() or training.parent != root.resolve()
                or train.get('run_dir') != pin['run_dir']):
            return None
        proof = read_pinned(folder, 'verified_host_readback.json', pin['verification_sha256'])
        result = read_pinned(folder, 'result.json', proof['sha256'])
        inputs = read_pinned(folder, 'inputs.json', result['inputs_sha256'])
        checkpoint = Path(result['checkpoint'])
        step = result['step']
        current, budget = train['training_steps']
        synth = result['synthetic']
        unique, planned = synth['consumed_unique'], synth['planned_unique']
        visits, rows = synth['occurrences'], result['trace_rows']
        tokens, total = synth['supervised_tokens'], result['all_supervised_tokens']
        observed = aware_time(observed_at)
        uid, identity_sha = exposure_training_identity(training, train, observed)
        if not all(type(x) is int for x in (step, current, budget, unique, planned, visits, rows, tokens, total)):
            return None
        if (proof['status'] != 'verified_logged_training_inputs_at_' + str(step) + '_only'
                or result['status'] != 'actual_training_prefix_by_language_verified'
                or not 0 < step <= current <= budget or budget != RECIPES['A_real_synth'][2]
                or (phase == 'Succeeded' and current != budget)
                or result['world'] != inputs['world'] or result['world'] != 16 or step != inputs['step']
                or inputs['training_rjob'] != train['rjob'] or inputs['training_uid'] != proof['training_uid']
                or uid != proof['training_uid']
                or proof['phase'] != 'Succeeded' or proof['client_exit'] != 0 or proof['business_exit'] != 0
                or not proof['writer_node'] or not proof['reader_node'] or proof['writer_node'] == proof['reader_node']
                or str(checkpoint) != inputs['checkpoint'] or checkpoint.name != f'checkpoint-{step}'
                or checkpoint.parent.parent != Path(inputs['checkpoint_root'])
                or checkpoint.parent.parent.name != Path(train['run_dir']).name
                or inputs['output'] != proof['report_jfs'] or proof['synthetic'] != synth
                or proof['trace_rows'] != rows or rows != 256 * step or rows != result['per_rank'] * 16
                or proof['all_supervised_tokens'] != total or not 0 < unique <= min(visits, planned)
                or visits > rows or not 0 < tokens <= total
                or not aware_time(result['at']) <= aware_time(proof['at']) <= observed):
            return None
        return {'step': step, 'unique': unique, 'planned': planned, 'visits': visits, 'rows': rows,
                'tokens': tokens, 'total_tokens': total, 'result_sha256': proof['sha256'],
                'verification_sha256': pin['verification_sha256'], 'training_uid': uid,
                'training_identity_sha256': identity_sha}
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return None


def newer_logged_exposure(root, pin, train, saved, observed_at):
    """Use a verified sample between checkpoints only if it extends this exact saved trace."""
    if not saved or not pin:
        return saved
    try:
        def pinned(path, digest):
            if not path.resolve().is_relative_to(root.resolve()) or path.stat().st_size > 1024 * 1024:
                raise ValueError('unexpected input report')
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError('input report changed')
            return json.loads(raw)

        folder = root / pin['directory']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', pin['directory']) or folder.resolve().parent != root.resolve():
            return saved
        p = pinned(folder / 'verified.json', pin['verification_sha256'])
        r = pinned(folder / 'result.json', p['result_sha256'])
        x = pinned(folder / 'inputs.json', r['inputs_sha256'])
        health = pinned(Path(x['health']), r['health_sha256'])
        uid = saved['training_uid']
        step = r['step']
        current, budget = train['training_steps']
        s, rows, total = r['synthetic'], r['observed_rows'], r['all_supervised_tokens']
        n, visits, tok = s['consumed_unique'], s['occurrences'], s['supervised_tokens']
        if (not all(type(i) is int for i in (step, n, visits, tok, rows, total))
                or r['status'] != 'verified_logged_A_inputs_through_observed_step'
                or not saved['step'] == p['previous_saved_step'] == r['prior_step'] < step <= current <= budget
                or not saved['result_sha256'] == r['prior_result_sha256'] == x['previous_sha256']
                or x['prior_proof_sha256'] != saved['verification_sha256']
                or not uid == p['training_uid'] == r['training_uid'] == x['training_uid'] == health['uid']
                or not train['rjob'] == r['training_rjob'] == x['training_job'] == health['rjob']
                or health['run_dir'] != train['run_dir'] or health['training_steps'] != [step, budget]
                or health['healthy_running'] is not True or x['health_sha256'] != r['health_sha256']
                or not step == p['verified_step'] == x['step'] or not budget == x['budget'] == r['budget']
                or p['cpu_terminal'] != 'Succeeded' or p['released'] is not True
                or any(type(p[k]) is not int or p[k] != 0 for k in ('business_exit', 'client_exit'))
                or not p['writer_node'] or not p['reader_node'] or p['writer_node'] == p['reader_node']
                or p['jfs'] != x['output'] or p['synthetic'] != s or p['all_supervised_tokens'] != total
                or r['world'] != 16 or not p['rows'] == rows == step * 256 == r['per_rank'] * 16
                or s['planned_unique'] != saved['planned'] or not saved['unique'] <= n <= min(visits, saved['planned'])
                or not saved['visits'] <= visits <= rows or not saved['tokens'] <= tok <= total
                or total < saved['total_tokens'] or not n - saved['unique'] <= visits - saved['visits'] <= rows - saved['rows']
                or tok - saved['tokens'] > total - saved['total_tokens']
                or not health['at'] == p['training_observed_at'] == r['training_observed_at']
                or not aware_time(health['at']) <= aware_time(r['at']) <= aware_time(p['at']) <= aware_time(observed_at)):
            return saved
        return {**saved, 'step': step, 'unique': n, 'visits': visits, 'rows': rows, 'tokens': tok,
                'total_tokens': total, 'result_sha256': p['result_sha256'],
                'verification_sha256': pin['verification_sha256'], 'source_kind': 'logged_prefix'}
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return saved


def final_document_digest(out, receipt):
    """Require the browser-verified final HTML and the matching signed Markdown at the portal."""
    proof = json.loads(receipt.read_bytes())
    document = out / 'final-comparison.md'
    if (proof.get('status') != 200 or proof.get('downloaded_the_signed_markdown') is not True
            or proof.get('html_sha256') != file_sha(out / 'final-comparison.html')
            or proof.get('markdown_sha256') != file_sha(document)):
        raise ValueError('final report does not match its browser verification')
    return proof['markdown_sha256']


def publish(root, out, now=None, lookup_missing=None, *, final_receipt=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        raise ValueError('report time must include timezone')
    out.mkdir(parents=True, exist_ok=True)
    with (root / 'hourly_report.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = root / 'hourly_report.latest.json'
        last = json.loads(receipt.read_text()) if receipt.exists() else None
        final_sha = final_document_digest(out, final_receipt) if final_receipt else None
        if last and last.get('final_document_sha256'):
            if ((final_sha and final_sha != last['final_document_sha256'])
                    or file_sha(out / 'latest.html') != last['html_sha256']
                    or file_sha(out / last['file']) != last['html_sha256']
                    or file_sha(out / 'latest.md') != last['closing_markdown_sha256']
                    or file_sha((out / last['file']).with_suffix('.md')) != last['closing_markdown_sha256']):
                raise ValueError('different final report or closing snapshot')
            return {'status': 'final_snapshot_already_published', 'file': last['file']}
        if last:
            previous = aware_time(last['generated_at'])
            age = (now - previous).total_seconds()
            if age < 0:
                raise ValueError('hourly report time moved backwards')
            # The publisher checks every few minutes. Starting each hour from the last actual
            # write lets this delay accumulate until an entire clock hour has no snapshot.
            next_hour = previous.astimezone(LOCAL).replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=1)
            if (not final_sha and now < next_hour and last.get('report_version') == REPORT_VERSION and
                    (out / last['file']).exists() and (out / 'latest.html').exists()):
                return {'status': 'not_due', 'next_after_seconds': math.ceil((next_hour - now).total_seconds())}
        source_paths = [root / 'pilot_watch.latest.json', root.parent / 'portal_src/pilot_qwen35.json']
        raw = [p.read_bytes() for p in source_paths]
        snapshot, pilot = (json.loads(x) for x in raw)
        config_path = root / 'pilot_watch.config.json'
        config_raw = config_path.read_bytes() if config_path.exists() else b'{}'
        snapshot, terminal_evidence = retained_success(
            snapshot, json.loads(config_raw), root / 'terminal_ledger_v1', now, lookup_missing)
        logs, acceptance_receipts, acceptance_hashes = {}, {}, {}
        for letter in ARMS.values():
            train = latest_attempt(snapshot['tasks'], 'train_arm_' + letter)
            if train.get('run_dir') and (train.get('platform') or {}).get('phase') == 'Running':
                logs[letter] = read_log(Path(train['run_dir']) / 'train.rank0.log')
            acceptance = latest_attempt(snapshot['tasks'], 'accept_arm_' + letter)
            path = acceptance.get('completion_path')
            content = None
            if path:
                try:
                    content = Path(path).read_bytes()
                except FileNotFoundError:
                    pass
            digest = hashlib.sha256(content).hexdigest() if content is not None else None
            name = next((key for key, task in snapshot['tasks'].items() if task is acceptance), None)
            if name in terminal_evidence and (
                    digest is None or digest != terminal_evidence[name]['completion_sha256']):
                # Revoke only this reporting projection. The receipt used for
                # identity matching must be the bytes validated by the ledger.
                acceptance['platform'] = None
                terminal_evidence.pop(name)
                continue
            if content is not None:
                acceptance_receipts[letter] = json.loads(content)
                acceptance_hashes[letter] = digest
        history = recorded_acceptances(snapshot, json.loads(config_raw), root / 'terminal_ledger_v1')
        audit = audit_scores(root, pilot, now.isoformat())
        report = make_report(snapshot, pilot, logs, now, acceptance_receipts, history, audit)
        add_recipe_comparisons(root, report, pilot, json.loads(config_raw).get('actions', {}), audit)
        reference_evidence = add_official_reference(root, report, now)
        train_a = latest_attempt(snapshot['tasks'], 'train_arm_a')
        saved = None if report['stale'] else verified_page_exposure(
            root, pilot.get('synthetic_page_audit'), train_a, snapshot['observed_at'])
        exposure = newer_logged_exposure(root, pilot.get('synthetic_page_trace'), train_a, saved, snapshot['observed_at'])
        if exposure:
            e = exposure
            report['notes'].append(
                f"A 截至第 {e['step']:,} 步已实际见过 {e['unique']:,} / {e['planned']:,} 张不同合成页"
                f"（{e['unique'] / e['planned']:.2%}）。同期合成页读取 {e['visits']:,} / {e['rows']:,} 次"
                f"（{e['visits'] / e['rows']:.2%}），占监督输出 token 的 {e['tokens'] / e['total_tokens']:.2%}。"
                + ("该步数取自训练输入日志，不是保存点；之后的读取另行核验。"
                   if e.get('source_kind') == 'logged_prefix' else "这是该步的累计实读量；之后的步数另行核验。"))
        if terminal_evidence:
            report['notes'].append('平台已回收的历史任务，按同一任务的已保存成功记录、退出码和产物摘要核验；不改变训练或评测放行条件。')
        if final_sha:
            if (report['stale'] or report['verified_finetuned_scores'] != 18
                    or report.get('verified_recipe_comparisons') != 18):
                raise ValueError('the frozen experiment and all 18 paired comparisons must be complete')
            report['final_document_sha256'] = final_sha
            report['completed'].append(['最终成绩单与同页实例', '48 项实测成绩、18 项配方差值、9 张同页实例已发布'])
            report['running'] = [['无', '全部评分与配方比较已完成', '—']]
            report['remaining'] = [['无', '本轮试点已交付', '—']]
            report['notes'] = ['两种预测使用同一份权重；参考模型沿用各自配置。B 的三个两阶段零分均为实测空输出。',
                               '每组仅一个训练种子，训练量不同。真实集使用模型共识标注；配对区间只衡量评测抽样不确定性。']
        file = now.astimezone(LOCAL).strftime('%Y%m%dT%H%M%S') + f'-v{REPORT_VERSION}.html'
        page, markdown = render(report, last['file'] if last else None)
        if final_sha:
            report['closing_markdown_sha256'] = hashlib.sha256(markdown.encode()).hexdigest()
        # The publisher lock and equality check preserve previously written snapshots.
        archive = out / file
        if archive.exists() and archive.read_text() != page:
            raise ValueError('hourly archive already exists with different content')
        atomic_write(archive, page)
        atomic_write(archive.with_suffix('.md'), markdown)
        atomic_write(out / 'latest.html', page)
        atomic_write(out / 'latest.md', markdown)
        record = {**report, 'report_version': REPORT_VERSION, 'file': file,
                  'html_sha256': hashlib.sha256(page.encode()).hexdigest(),
                  'source_sha256': {str(p): hashlib.sha256(b).hexdigest() for p, b in zip(source_paths, raw)},
                  'watch_config_sha256': hashlib.sha256(config_raw).hexdigest(),
                  'retained_terminal_evidence': terminal_evidence, 'official_reference_evidence': reference_evidence,
                  'recorded_acceptance_evidence': history, 'synthetic_page_exposure': exposure,
                  'acceptance_sha256': acceptance_hashes,
                  'log_evidence': {k: {f: v[f] for f in ('mtime', 'tail_sha256', 'bytes_read') if f in v}
                                   for k, v in logs.items()}}
        atomic_write(receipt, json.dumps(record, ensure_ascii=False, indent=2))
        return {'status': 'hourly_report_published', 'file': file, 'html_sha256': record['html_sha256']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--final-receipt', type=Path, help='Publish a closing snapshot after browser verification of the signed report.')
    args = parser.parse_args()
    print(json.dumps(publish(args.root, args.out, lookup_missing=lookup_missing_job, final_receipt=args.final_receipt), ensure_ascii=False))
