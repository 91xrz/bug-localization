"""Use the registered complete distilled baseline and its two fixed controls."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--variant', choices=('original_0p6b', 'max_only', 'full_distilled'))
    parser.add_argument('--seed', type=int, choices=(20261203, 20261204))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--fresh-joint', action='store_true', help='Diagnostic: bypass original-joint reference cache')
    parser.add_argument('--input-json', type=Path)
    parser.add_argument('--prior-json', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    current = read(ROOT / 'configs/baselines/current_reranking.json')
    definition_path = ROOT / current['definition']
    if sha(definition_path) != current['definition_sha256']:
        raise ValueError('Registered baseline definition changed')
    definition = read(definition_path)
    if current['id'] != definition['id'] or definition['status'] != 'frozen':
        raise ValueError('Invalid current reranking baseline')
    bundle = ROOT / definition['bundle']
    manifest_path = bundle / 'manifest.json'
    if sha(manifest_path) != definition['manifest_sha256']:
        raise ValueError('Registered frozen bundle changed')
    relative = 'code/scripts/experiments/run_frozen_distilled_baseline.py'
    entrypoint = bundle / relative
    if sha(entrypoint) != read(manifest_path)['files'][relative]['sha256']:
        raise ValueError('Frozen inference entrypoint changed')
    command = [sys.executable, str(entrypoint), '--bundle', str(bundle),
               '--manifest-sha256', definition['manifest_sha256']]
    if args.check_only:
        command.append('--verify-only')
    else:
        if not all((args.input_json, args.prior_json, args.output)):
            parser.error('Provide --input-json, --prior-json and a new --output, or use --check-only')
        command += ['--variant', args.variant or definition['default_variant'], '--device', args.device,
                    '--input-json', str(args.input_json), '--prior-json', str(args.prior_json), '--output', str(args.output)]
        if args.seed is not None:
            command += ['--seed', str(args.seed)]
        if args.fresh_joint:
            command.append('--fresh-joint')
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
