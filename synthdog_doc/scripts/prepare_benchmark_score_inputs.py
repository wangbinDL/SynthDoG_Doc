"""Freeze complete prediction attempts and materialize every expected page.

The raw attempts remain intact, including failed and terminal outcomes. Run on
a worker when the prediction files live on JFS, after their writers have exited.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from bench_collect import page_of


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_coverage(rows, expected):
    observed = set()
    for row in rows:
        identity = page_of(row)
        if not identity:
            raise ValueError('prediction has no page identity')
        observed.add(identity)
    if observed != expected:
        raise ValueError(f'prediction coverage mismatch: missing={len(expected - observed)}, '
                         f'unexpected={len(observed - expected)}')
    return {'pages': len(observed), 'attempts': len(rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--models', nargs='+', required=True)
    args = parser.parse_args()
    pages = [json.loads(line)['name'] for line in args.manifest.read_text().splitlines() if line.strip()]
    expected = set(pages)
    if not pages or len(pages) != len(expected):
        raise ValueError('empty or duplicated benchmark page manifest')
    if len(set(args.models)) != len(args.models):
        raise ValueError('duplicated model in scoring batch')
    spec = {'manifest_sha256': sha256(args.manifest), 'pages': len(pages), 'models': {}}
    for model in args.models:
        if Path(model).name != model:
            raise ValueError('model must be a file basename')
        source = args.raw / (model + '.jsonl')
        before = sha256(source)
        rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        coverage = check_coverage(rows, expected)
        if sha256(source) != before:
            raise ValueError('prediction writer is still changing the source')
        spec['models'][model] = {'sha256': before, 'source': str(source), **coverage}
    spec_path = args.out / 'INPUTS.json'
    if spec_path.exists():
        if json.loads(spec_path.read_text()) != spec:
            raise ValueError('scoring input identity changed; use a new output directory')
    elif args.out.exists() and any(args.out.iterdir()):
        raise ValueError('unrecognized nonempty output directory')
    (args.out / 'raw').mkdir(parents=True, exist_ok=True)
    for model, entry in spec['models'].items():
        target = args.out / 'raw' / (model + '.jsonl')
        if not target.exists():
            temporary = target.with_suffix('.tmp')
            shutil.copyfile(entry['source'], temporary)
            if sha256(temporary) != entry['sha256']:
                raise ValueError('prediction changed during snapshot')
            temporary.replace(target)
        elif sha256(target) != entry['sha256']:
            raise ValueError('previous raw snapshot changed')
    spec_path.write_text(json.dumps(spec, indent=2))
    subprocess.run([sys.executable, str(Path(__file__).with_name('bench_collect.py')),
                    '--run', str(args.out), '--manifest', str(args.manifest)], check=True)
    for model in args.models:
        have = {path.stem for path in (args.out / 'md' / model).glob('*.md')}
        if have != expected:
            raise ValueError('Markdown page coverage changed while collecting predictions')
    print('SCORE_INPUTS_FROZEN', json.dumps(spec), flush=True)


if __name__ == '__main__':
    main()
