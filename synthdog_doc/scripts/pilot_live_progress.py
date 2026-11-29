"""Project observed pilot job states without equating steps with acceptance."""
import datetime
import re

ARMS = {'A_real_synth': 'a', 'B_synth': 'b', 'C_synth_elements': 'c'}


def display_time(value):
    """Keep machine timestamps precise while showing seconds in local reports."""
    try:
        stamp = datetime.datetime.fromisoformat(value.replace('Z', '+00:00'))
        if stamp.tzinfo is None:
            return value
        local = datetime.timezone(datetime.timedelta(hours=8))
        return stamp.astimezone(local).strftime('%Y-%m-%d %H:%M:%S') + '（UTC+8）'
    except (AttributeError, TypeError, ValueError):
        return value


def failed(task):
    return ((task.get('platform') or {}).get('phase') in ('Failed', 'Stopped') or
            any(task.get(key) is not None and str(task[key]) != '0'
                for key in ('business_exit', 'client_exit')))


def accepted(task, status):
    return (task.get('artifact_status') == status and
            str(task.get('business_exit')) == '0' and str(task.get('client_exit')) == '0')


def latest_attempt(tasks, name):
    attempts = [(0, tasks.get(name, {}))]
    for key, task in tasks.items():
        match = re.fullmatch(re.escape(name) + r'_retry([1-9][0-9]*)', key)
        if match:
            attempts.append((int(match.group(1)), task))
    return max(attempts, key=lambda item: item[0])[1]


def arm_status(tasks, letter):
    train = latest_attempt(tasks, 'train_arm_' + letter)
    acceptance = latest_attempt(tasks, 'accept_arm_' + letter)
    evaluation = latest_attempt(tasks, 'eval_arm_' + letter)
    for label, task in [('训练', train), ('训练验收', acceptance), ('评测推理', evaluation)]:
        if failed(task):
            return label + '任务未成功，正在核查'
    phase = (train.get('platform') or {}).get('phase')
    evaluation_phase = (evaluation.get('platform') or {}).get('phase')
    if evaluation.get('artifact_status') == 'inference_complete':
        return '预测产物已生成；评分进度见结果表'
    if evaluation_phase == 'Running':
        shards = evaluation.get('progress') or {}
        complete = sum(value.get('stage') == 'complete' for value in shards.values())
        return f'评测推理中；完成 {complete} / 8 个分片'
    if evaluation_phase in ('Pending', 'Starting', 'Queued'):
        if (accepted(acceptance, 'training_accepted') and phase == 'Succeeded' and
                str(train.get('client_exit')) == '0'):
            return '训练已验收，评测等待卡位'
        return '评测等待卡位；训练验收状态待核对'
    if accepted(acceptance, 'training_accepted'):
        if phase != 'Succeeded' or str(train.get('client_exit')) != '0':
            return '已有验收记录，训练终态待核对'
        return '训练及存点验收通过，等待评测'
    steps = train.get('training_steps')
    if steps is not None:
        if (not isinstance(steps, list) or len(steps) != 2 or
                any(type(value) is not int for value in steps) or
                not 0 <= steps[0] <= steps[1] or steps[1] <= 0):
            raise ValueError('invalid observed optimizer-step budget')
        if steps[0] == steps[1]:
            return f'已到 {steps[1]:,} 步，等待存点与数据消费验收'
        if phase == 'Running':
            return f'训练中：{steps[0]:,} / {steps[1]:,} 步'
        return f'最近进度 {steps[0]:,} / {steps[1]:,} 步；运行状态待核对'
    if phase == 'Succeeded':
        return '训练任务已退出，等待存点与数据消费验收'
    if phase == 'Running':
        return '已分配训练节点，核验输入或加载模型中'
    if phase in ('Pending', 'Starting', 'Queued') or train.get('tmux_alive'):
        return '训练已提交，等待整机卡位'
    if letter == 'a' and 'remix_full' in tasks:
        remix = tasks['remix_full']
        verification = latest_attempt(tasks, 'accept_remixed_recipe')
        if failed(remix):
            return '数据顺序处理未成功，正在核查'
        if failed(verification):
            return '最终数据验收任务未成功，正在核查'
        verification_phase = (verification.get('platform') or {}).get('phase')
        if accepted(verification, 'training_ready'):
            if verification_phase != 'Succeeded':
                return '数据验收产物已生成，等待任务终态核对'
            return '数据与读取顺序已验收，准备提交训练'
        if remix.get('artifact_status') == 'frozen':
            if verification_phase == 'Running':
                return '样本重排已完成，正在核验最终文件与读取顺序'
            if verification_phase in ('Pending', 'Starting', 'Queued') or verification.get('tmux_alive'):
                return '样本重排已完成，最终验收等待 CPU 资源'
            return '样本重排已完成，等待最终数据验收'
        progress = remix.get('progress') or {}
        if progress.get('stage') == 'permuting_fragments':
            return f"打乱训练样本顺序：{progress['done']:,} / {progress['total']:,} 个源分片"
        if progress.get('stage') == 'merging_shuffled_fragments':
            return f"写入重排后的训练文件：{progress['done']} / {progress['total']} 组"
    if tasks.get('prepare_formal_configs', {}).get('artifact_status') == 'formal_launches_verified':
        return '训练输入已验收，等待前序任务与卡位'
    if tasks.get('freeze', {}).get('artifact_status') == 'frozen':
        return '数据已冻结，正在核验最终训练文件'
    if accepted(tasks.get('accept_long_canary', {}), 'long_canary_accepted'):
        return '训练数据整理中；长样本训练验证已通过'
    return '训练准备中，等待数据与长样本验证'


def project_progress(snapshot, now=None, max_age_seconds=300):
    now = now or datetime.datetime.now(datetime.timezone.utc)
    observed = datetime.datetime.fromisoformat(snapshot['observed_at'].replace('Z', '+00:00'))
    if now.tzinfo is None or observed.tzinfo is None:
        raise ValueError('progress observations require explicit time zones')
    age = (now - observed).total_seconds()
    if age < -60:
        raise ValueError('progress snapshot is unexpectedly in the future')
    stale = age > max_age_seconds
    statuses = {arm: arm_status(snapshot.get('tasks', {}), letter)
                for arm, letter in ARMS.items()}
    if stale:
        statuses = {arm: '状态观测已过期；上次：' + value for arm, value in statuses.items()}
    local = datetime.timezone(datetime.timedelta(hours=8))
    return {'observed_at': observed.astimezone(local).isoformat(),
            'stale': stale, 'arms': statuses}
