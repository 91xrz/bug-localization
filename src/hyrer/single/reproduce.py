"""Prove that the three data bundles suffice to regenerate the published tables."""
import os
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.embeddings import digest
from .archive import verify_bundle
from .common import CFG, RUN, check, revision
from .public import MANIFEST, verify


def unpack(root, group):
    bundle = RUN/'cache'/f'blranker-{group}.tar'
    record = read_json(RUN/'manifests'/f'{group}.json.gz')
    check(record['group']==group and record['config_sha256']==digest(CFG) and not record['failed']
          and record['success']==len(record['entries']) and record['bytes']==bundle.stat().st_size
          and sha256_file(bundle)==record['archive_sha256'], bundle)
    verify_bundle(bundle,record['entries'],restore_root=root)
    print('Restored and verified',group,record['success'],'files',flush=True)


def source_tree(root, commit, exclude='results/blranker'):
    # A clean export deliberately omits the tables being reproduced.
    source = root/'source.tar'
    subprocess.run(['git','archive','--format=tar','--output',source,commit,'--','.',
                    ':(exclude)'+exclude],cwd=ROOT,check=True)
    with tarfile.open(source) as archive:
        archive.extractall(root, filter='data')
    check(not (root/exclude).exists() and not (root/'artifacts').exists(), root)
    (root/'models').symlink_to((ROOT/'models').resolve(strict=True),target_is_directory=True)


def check_ghrb():
    from .ghrb_queue import GROUP
    from .ghrb_verify import verify as verify_ghrb
    check_supplement(GROUP, 'ghrb', verify_ghrb)


def check_s2():
    from .s2_queue import GROUP
    from .s2_verify import verify as verify_s2
    check_supplement(GROUP, 's2', verify_s2)


def check_rq3():
    from .rq3_queue import GROUP
    from .rq3_verify import verify as verify_rq3
    check_supplement(GROUP, 'rq3', verify_rq3)


def check_supplement(group, name, validate):
    validate()
    commit = revision()
    print('Reproducing', group, 'from Git', commit, flush=True)
    with TemporaryDirectory(dir=ROOT/'artifacts', prefix=name+'-restore-') as folder:
        root = Path(folder)
        source_tree(root, commit, 'results/'+group)
        unpack(root, group)
        check(not (root/'artifacts/work'/group).exists(), 'Unexpected supplementary cache')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
        subprocess.run(['bash',f'scripts/blranker_{name}.sh','--analysis'], cwd=root, env=env, check=True)
        manifest = ROOT/'results'/group/'manifest.json'
        check(sha256_file(root/manifest.relative_to(ROOT))==sha256_file(manifest), group+' output changed')
        print('Reproduced all', group, 'tables from the supplementary archive.', flush=True)


def run():
    verify()
    commit = revision()
    print('Reproducing from Git',commit,flush=True)
    with TemporaryDirectory(dir=ROOT/'artifacts',prefix='restore-') as folder:
        root = Path(folder)
        source_tree(root,commit)
        for group in ('inputs','structural','inference'):
            unpack(root,group)
        check(not (root/'artifacts/work/analysis').exists(),'Expected a fresh statistical replay')
        env = dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
        for option in ('--analysis','--check-results'):
            cmd = ['bash','scripts/blranker.sh',option]
            try:
                subprocess.run(cmd,cwd=root,env=env,check=True)
            except subprocess.CalledProcessError:
                log = root/'artifacts/logs/analysis.log'
                if log.exists():
                    print(log.read_text()[-4000:],flush=True)
                raise
        expected = read_json(MANIFEST)['sha256']
        actual = read_json(root/MANIFEST.relative_to(ROOT))['sha256']
        changed = sorted(k for k in actual.keys() | expected.keys() if actual.get(k)!=expected.get(k))
        check(not changed, ('Independent replay changed files',changed))
        print('Reproduced all',len(actual),'manifest entries including',
              sum(k.startswith('results/blranker/') for k in actual),'result files.',flush=True)


if __name__=='__main__':
    run()
