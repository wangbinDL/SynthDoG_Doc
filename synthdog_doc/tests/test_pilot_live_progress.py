"""The portal must not turn finished steps or stale state into accepted training."""
import datetime
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pilot_live_progress import project_progress  # noqa: E402

NOW = datetime.datetime(2026, 11, 29, 5, 0, tzinfo=datetime.timezone.utc)


def state(tasks, age=0):
    return {'observed_at': (NOW - datetime.timedelta(seconds=age)).isoformat(), 'tasks': tasks}


def test_final_step_is_not_accepted_training():
    tasks = {'train_arm_b': {'platform': {'phase': 'Succeeded'}, 'client_exit': '0',
                             'training_steps': [798, 798]}}
    result = project_progress(state(tasks), NOW)['arms']['B_synth']
    assert '798' in result and '等待存点与数据消费验收' in result
    assert '验收通过' not in result


def test_failure_wins_over_progress_and_an_acceptance_file():
    tasks = {'train_arm_b': {'platform': {'phase': 'Failed'}, 'client_exit': '0',
                             'training_steps': [798, 798]},
             'accept_arm_b': {'artifact_status': 'training_accepted',
                              'business_exit': '0', 'client_exit': '0'}}
    assert '未成功' in project_progress(state(tasks), NOW)['arms']['B_synth']


def test_stale_observation_is_explicit_in_every_arm():
    result = project_progress(state({}, age=301), NOW)
    assert result['stale']
    assert all('观测已过期' in value for value in result['arms'].values())


def test_accepted_record_requires_successful_training_terminal_state():
    tasks = {'accept_arm_b': {'artifact_status': 'training_accepted',
                              'business_exit': '0', 'client_exit': '0'}}
    assert '终态待核对' in project_progress(state(tasks), NOW)['arms']['B_synth']
    tasks['train_arm_b'] = {'platform': {'phase': 'Succeeded'}, 'client_exit': '0'}
    assert '训练及存点验收通过' in project_progress(state(tasks), NOW)['arms']['B_synth']


@pytest.mark.parametrize('phase', ['Pending', 'Starting', 'Queued'])
def test_queued_evaluation_does_not_prove_training_was_accepted(phase):
    tasks = {'train_arm_b': {'platform': {'phase': 'Running'},
                             'training_steps': [321, 798]},
             'eval_arm_b': {'platform': {'phase': phase}}}
    assert project_progress(state(tasks), NOW)['arms']['B_synth'] == (
        '评测等待卡位；训练验收状态待核对')
    tasks['accept_arm_b'] = {'artifact_status': 'training_accepted',
                             'business_exit': '0', 'client_exit': '0'}
    assert '训练已验收' not in project_progress(state(tasks), NOW)['arms']['B_synth']
    tasks['train_arm_b']['platform']['phase'] = 'Succeeded'
    assert '训练已验收' not in project_progress(state(tasks), NOW)['arms']['B_synth']
    tasks['train_arm_b']['client_exit'] = '0'
    assert project_progress(state(tasks), NOW)['arms']['B_synth'] == '训练已验收，评测等待卡位'


@pytest.mark.parametrize('steps', [[799, 798], [1, 0], [True, 798], [2.5, 798]])
def test_malformed_step_budget_cannot_be_displayed_as_real_progress(steps):
    with pytest.raises(ValueError, match='optimizer-step'):
        project_progress(state({'train_arm_b': {'training_steps': steps}}), NOW)


def test_successful_long_diagnostic_does_not_imply_formal_training_started():
    tasks = {'accept_long_canary': {'artifact_status': 'long_canary_accepted',
                                    'business_exit': '0', 'client_exit': '0'}}
    result = project_progress(state(tasks), NOW)
    assert all('数据整理中' in value and '验证已通过' in value for value in result['arms'].values())


def test_recovery_running_is_not_masked_by_retired_mount_failure():
    tasks = {'remix_full': {'artifact_status': 'frozen'},
             'accept_remixed_recipe': {'platform': {'phase': 'Failed'}, 'client_exit': '1'},
             'accept_remixed_recipe_retry1': {'platform': {'phase': 'Running'}}}
    result = project_progress(state(tasks), NOW)['arms']['A_real_synth']
    assert '正在核验最终文件' in result
    assert '未成功' not in result and '已验收' not in result


def test_queued_recovery_does_not_claim_validation_has_run():
    tasks = {'remix_full': {'artifact_status': 'frozen'},
             'accept_remixed_recipe': {'platform': {'phase': 'Failed'}},
             'accept_remixed_recipe_retry1': {'platform': {'phase': 'Pending'}}}
    result = project_progress(state(tasks), NOW)['arms']['A_real_synth']
    assert '等待 CPU 资源' in result
    assert '正在核验' not in result and '已验收' not in result


def test_latest_failed_recovery_wins_over_older_success():
    tasks = {'remix_full': {'artifact_status': 'frozen'},
             'accept_remixed_recipe_retry2': {'platform': {'phase': 'Succeeded'},
                 'artifact_status': 'training_ready', 'business_exit': '0', 'client_exit': '0'},
             'accept_remixed_recipe_retry10': {'platform': {'phase': 'Failed'}}}
    assert '验收任务未成功' in project_progress(state(tasks), NOW)['arms']['A_real_synth']


def test_training_queue_retry_is_not_masked_by_original_client_timeout():
    tasks = {'train_arm_c': {'platform': {'phase': 'Pending'}, 'client_exit': '1'},
             'train_arm_c_retry1': {'platform': {'phase': 'Pending'}}}
    result = project_progress(state(tasks), NOW)['arms']['C_synth_elements']
    assert result == '训练已提交，等待整机卡位'


def test_latest_failed_training_retry_wins_over_old_completed_steps():
    tasks = {'train_arm_c': {'platform': {'phase': 'Succeeded'}, 'client_exit': '0',
                             'training_steps': [7817, 7817]},
             'train_arm_c_retry2': {'platform': {'phase': 'Running'},
                                   'training_steps': [100, 7817]},
             'train_arm_c_retry10': {'platform': {'phase': 'Pending'}, 'client_exit': '1'}}
    assert '训练任务未成功' in project_progress(state(tasks), NOW)['arms']['C_synth_elements']


def test_recovery_requires_platform_success_before_claiming_acceptance():
    task = {'artifact_status': 'training_ready', 'business_exit': '0', 'client_exit': '0',
            'platform': {'phase': 'Running'}}
    tasks = {'remix_full': {'artifact_status': 'frozen'}, 'accept_remixed_recipe_retry1': task}
    assert '终态核对' in project_progress(state(tasks), NOW)['arms']['A_real_synth']
    task['platform']['phase'] = 'Succeeded'
    assert '已验收' in project_progress(state(tasks), NOW)['arms']['A_real_synth']
