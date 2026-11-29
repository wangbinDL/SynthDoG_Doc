"""Guard benchmark identity and terminal outcomes without contacting a model."""
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from synthdog_doc import llm  # noqa: E402

spec = importlib.util.spec_from_file_location('bench_api', ROOT / 'scripts/bench_api.py')
bench_api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench_api)
collect_spec = importlib.util.spec_from_file_location('bench_collect', ROOT / 'scripts/bench_collect.py')
bench_collect = importlib.util.module_from_spec(collect_spec)
collect_spec.loader.exec_module(bench_collect)


def test_refusal_is_terminal_even_with_available_retries():
    with patch.object(llm, 'key_and_base', return_value=('unused', 'https://unused')), \
            patch.object(llm, '_claude', side_effect=llm.TerminalResponseError('model refused stop=refusal')) as api, \
            patch.object(llm.time, 'sleep') as sleep:
        with pytest.raises(llm.TerminalResponseError):
            llm.call('claude-test', 'test', retries=4)
        assert api.call_count == 1
        sleep.assert_not_called()


@pytest.mark.parametrize('stop', ['refusal', 'content_filter', 'SAFETY', 'RECITATION'])
def test_partial_text_does_not_hide_a_refusal(stop):
    with pytest.raises(llm.TerminalResponseError):
        llm._finish('partial output', stop, None, 'model', {})


def test_resume_only_retries_infrastructure_failures(tmp_path):
    out = tmp_path / 'raw.jsonl'
    rows = [{'record_id': f'{st}.png', 'status': st}
            for st in ['ok', 'refused', 'truncated', 'empty', 'error']]
    rows.append({'record_id': 'auth.png', 'status': 'error', 'retryable': False})
    out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert bench_api.completed_ids(out) == {'ok.png', 'refused.png', 'truncated.png', 'empty.png', 'auth.png'}


def test_official_png_and_legacy_jpg_keep_their_identity(tmp_path):
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text('\n'.join(json.dumps(v) for v in [
        {'name': 'official', 'image': 'official.png'}, {'name': 'legacy'},
        {'name': 'mounted', 'image_path': '/jfs/images/mounted.png'}]))
    assert bench_api.page_inputs(manifest, '/images') == [
        ('official.png', '/images/official.png'), ('legacy.jpg', '/images/legacy.jpg'),
        ('mounted.png', '/jfs/images/mounted.png')]


def test_benchmark_preserves_truncated_output_without_retry():
    with patch.object(llm, 'call', return_value=('partial', {'stop': 'length'})):
        result = bench_api.run_one('unused.png', 'model', 'medium', 8192, 60)
    assert result['status'] == 'truncated'
    assert result['response'] == 'partial'
    assert result['retryable'] is False


def test_api_image_bounds_preserve_small_original_and_resize_oversized(tmp_path):
    import base64
    import io
    small = tmp_path / 'small.png'
    Image.new('RGB', (20, 10), 'white').save(small)
    media, encoded, info = llm._image_payload(small, max_side=30, max_bytes=2000)
    assert media == 'image/png'
    assert base64.b64decode(encoded) == small.read_bytes()
    assert info['transformed'] is False
    large = tmp_path / 'large.png'
    Image.new('RGB', (20, 90), 'white').save(large)
    media, encoded, info = llm._image_payload(large, max_side=30, max_bytes=2000)
    data = base64.b64decode(encoded)
    assert media == 'image/jpeg' and info['transformed'] is True
    assert len(data) <= 2000
    with Image.open(io.BytesIO(data)) as im:
        assert max(im.size) <= 30


def test_image_repair_does_not_reopen_refusals_or_auth_errors(tmp_path):
    out = tmp_path / 'raw.jsonl'
    rows = [
        {'record_id': 'oversized.png', 'status': 'error', 'retryable': False,
         'error': 'HTTP 400: image dimensions exceed max allowed size'},
        {'record_id': 'refused.png', 'status': 'refused', 'retryable': False},
        {'record_id': 'auth.png', 'status': 'error', 'retryable': False, 'error': 'HTTP 403'},
    ]
    out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert bench_api.completed_ids(out, repair_image_errors=True) == {'refused.png', 'auth.png'}


def test_connection_refused_is_not_a_model_refusal():
    assert bench_api.classify_error('Connection refused') == 'error'


def test_mineru_official_names_with_dots_are_not_stripped_twice():
    assert bench_collect.page_of({'record_id': 'PPT_11.2013_page_029',
                                  'image_path': '/images/PPT_11.2013_page_029.png'}) == 'PPT_11.2013_page_029'
