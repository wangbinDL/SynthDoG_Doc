"""Build an isolated, hash-pinned runtime without editing shared evaluators."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from freeze_pilot_eval import sha_file

UPSTREAM = {
    'infer_meta.py': 'd5629af7e434c8e0d5e10f3755d0c94ba09ef3d514650d4461039049fe375e5a',
    'sizing.py': '64cc1ba7a57ac6b5aa482e87d4d5f5abf3e2bb893573f81cb3e757c7300c5eac',
    'twostage_build.py': '5694dd6c71ecf5e1c2aebb32f6a0b30bff4ae2597a4742355c434db964cfb5d6',
}
TWOSTAGE = {
    'ts_build.py': '2a01e73fc5639776f79126c0b86c31bc24dc171ceebfd2f9ce0f4b27e3448fb8',
    'ts_build11.py': 'bc0ae028f97c54d3312c5ceffdc8ac11d669d94eb46ab3f914b48a7e1b1c58d1',
}
PATCHED_VLLM = 'bb3e3194d63c7866371460aefa1a86f3090756b2450e41e3c169731cc83e0a7f'
IMAGE = 'registry.platform.shaipower.com/shai-core/ocr-serve@sha256:71649e6f65c0d1ed270af856accefb0bb68659f5d0f4bd5fd1c7a5d66a8b6f10'
NOTE = ('v2 supersedes diagnostic v1 before any full inference. Same generation/prompts; '
        'explicit training and native Qwen layout schema normalization.')


def copy_checked(source, target, expected):
    if sha_file(source) != expected:
        raise ValueError(f'upstream revision differs from the reviewed runtime: {source}')
    shutil.copyfile(source, target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--upstream-evaluate', type=Path, required=True)
    ap.add_argument('--upstream-twostage', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise ValueError('runtime output must be new; never edit a frozen runtime')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scripts = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix=args.out.name + '.building-', dir=args.out.parent) as temporary:
        root = Path(temporary) / 'runtime'
        module = root / 'docparse/evaluate'
        module.mkdir(parents=True)
        (root / 'docparse/__init__.py').touch()
        (module / '__init__.py').touch()
        for name, expected in UPSTREAM.items():
            copy_checked(args.upstream_evaluate / name, module / name, expected)
        for name, expected in TWOSTAGE.items():
            copy_checked(args.upstream_twostage / name, root / name, expected)
        shutil.copyfile(args.upstream_evaluate / 'vllm_infer.py', module / 'vllm_infer.py')
        with (scripts / 'patches/pilot_vllm_generation.patch').open('rb') as patch:
            subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-d', str(root)],
                           stdin=patch, check=True)
        if sha_file(module / 'vllm_infer.py') != PATCHED_VLLM:
            raise ValueError('patched vLLM source does not match the reviewed revision')
        for name in ['freeze_pilot_eval.py', 'pilot_twostage.py', 'run_pilot_eval.py']:
            shutil.copyfile(scripts / name, root / name)
        files = {str(path.relative_to(root)): sha_file(path) for path in sorted(root.rglob('*.py'))}
        report = {'files': files, 'inference_image': IMAGE, 'upstream_note': NOTE}
        (root / 'CODE.json').write_text(json.dumps(report, indent=2))
        root.rename(args.out)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
