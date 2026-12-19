"""Generate one hypothesis using a retained native-model sensitivity arm."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))


def main():
    from hyrer.config import ROOT, read_json, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=['mistral7b','qwen25coder7b','gemma4_12b','qwen25_7b'], required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'experiments/sensitivity/generators.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from hyrer.hypothesis.alternatives import NativeGenerator, AdditionalNativeGenerator
    from hyrer.hypothesis.generation import parse_hypothesis
    from hyrer.retrieval.embeddings import digest
    report = args.report.read_bytes().decode('utf-8')
    if not report.strip():
        parser.error('The report must be nonempty')
    kind = AdditionalNativeGenerator if args.arm in ('gemma4_12b','qwen25_7b') else NativeGenerator
    generator = kind(ROOT, read_json(args.config), args.arm, {'selection_sha256':digest({'body':report})})
    inputs = generator.tokenize({'original_report':report})
    record = dict(identity=generator.identity, status='failed', input_tokens=len(inputs['input_ids'][0]))
    if record['input_tokens']>generator.settings['max_input_tokens']:
        record['error']='Input exceeds limit'
    else:
        response=generator.complete(inputs)
        record.update(response)
        try:
            hypothesis=parse_hypothesis(response['raw'],response['finished'])
        except ValueError as error:
            record['error']=str(error)
        else:
            record.update(status='ok',hypothesis=hypothesis)
            write_json(args.output.with_name(args.output.stem+'-hypothesis.json'),hypothesis)
    write_json(args.output,record)
    if record['status']!='ok':
        raise SystemExit(1)


if __name__=='__main__':
    main()
