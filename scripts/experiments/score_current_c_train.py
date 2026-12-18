"""Score SWE train only, with the frozen, single-seed E3 adapter. Never write to the training run."""
import argparse
from pathlib import Path

from evaluate_shared_lora import predict
from prepare_shared_lora import ROOT, checked, read, require, sha
from run_frozen_shared_lora import BUNDLE, verify
from score_shared_lora import load_scorer
from bug_localization.swe_protocol import SWEProtocol


def inventory(split):
    if split not in ('train', 'validation'):
        raise ValueError('Only train and validation are available for the weight study')
    registry = verify(full=False)
    files = checked(BUNDLE / 'manifest.json', registry['manifest_sha256'])
    name = f'data/{split}.json'
    rows = checked(BUNDLE / name, files[name])
    protocol = SWEProtocol()
    for row, meta in zip(rows, protocol.reports(split), strict=True):
        require(all(row[k] == v for k, v in meta.items()), 'Wrong SWE identity')
    adapter = registry['adapters']['kd']
    identity = dict(arm='E3', max=adapter, joint=adapter, protocol=files['protocol.json'], split=split)
    if split == 'train':
        identity.update(bundle=registry['manifest_sha256'], scorer=sha(Path(__file__)))
    return rows, identity


def score_train(folder, device, shard, shards):
    from train_c_lora import load_adapter
    rows, identity = inventory('train')
    rr = load_scorer('kd', device)
    expected = read(BUNDLE / 'supervision/base/model.json')['model']
    require(rr.identity['files_sha256'] == expected['files_sha256'], 'Student files changed')
    load_adapter(rr, BUNDLE / 'models/kd')
    for _ in predict(folder, rows, identity, rr, shard=shard, shards=shards):
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    score_train(args.output, args.device, args.shard, args.shards)
