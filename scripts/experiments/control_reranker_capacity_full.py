"""Run both full-SWE reranker arms and generate their audited comparison."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.batch import write_json


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'results/reranker_capacity/20261202_full2294')
    parser.add_argument('--wait-for-preparation', action='store_true',
                        help='Wait for an already running preparation process to release its lock')
    args = parser.parse_args()
    out = args.output.resolve()
    if args.wait_for_preparation:
        if not (out / 'prepare.lock').exists():
            raise ValueError('No preparation has been started')
        print('waiting for complete frozen inputs', flush=True)
        with (out / 'prepare.lock').open('a') as preparation_lock:
            fcntl.flock(preparation_lock, fcntl.LOCK_EX)
            if not (out / 'preparation.json').is_file():
                raise ValueError('Preparation stopped before completing all inputs and cache imports')
    if not (out / 'protocol.json').is_file():
        raise ValueError('Prepare and freeze the experiment before starting workers')
    logs = out / 'logs'
    logs.mkdir(exist_ok=True)
    with (out / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                   MKL_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
        state = {'stage': 'running', 'pid': os.getpid(), 'started_unix': time.time(),
                 'expected_reports_per_arm': 2294, 'cached_reports_per_arm': 500,
                 'new_reports_per_arm': 1794, 'workers': {}}
        children, handles = {}, []

        def save():
            state['updated_unix'] = time.time()
            state['progress'] = {arm: read(out / 'arms' / arm / 'progress.json')
                                 for arm in ('4B', '8B')
                                 if (out / 'arms' / arm / 'progress.json').exists()}
            write_json(out / 'status.json', state)
            now = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')
            stages = {'running': '运行中', 'auditing': '评分已完成，正在核验',
                      'completed': '全部完成并通过核验', 'failed': '已停止，需要检查错误日志'}
            lines = ['# 4B／8B 全量 SWE 实验进度', '',
                     f"状态：{stages[state['stage']]}。更新时间：{now}（北京时间）。", '',
                     '每组共2,294条；复用核验一致的500条，新增评分1,794条。', '',
                     '| 模型 | 已保存结果 | 目标 | GPU |', '|---|---:|---:|---:|']
            for arm, gpu in [('4B', 1), ('8B', 0)]:
                count = len(list((out / 'arms' / arm / 'records').glob('*.json')))
                lines.append(f'| {arm} | {count} | 2294 | {gpu} |')
            lines += ['', '候选、输入、模型权重及融合系数均冻结。原有上游失败保留计零；'
                      '其余1,794条属于历史报告，不称为新盲测。', '']
            if state['stage'] == 'completed':
                lines += ['[完整报告](analysis/report.md) · [核验结果](analysis/independent_audit.json)', '']
            elif state['stage'] == 'failed':
                lines += ['错误信息保存在[状态文件](status.json)及logs目录；已完成检查点可恢复。', '']
            else:
                lines += ['全部评分完成后自动汇总全量、原500条和其余1,794条结果。', '']
            temp = out / 'progress.md.tmp'
            temp.write_text('\n'.join(lines))
            temp.replace(out / 'progress.md')

        def launch(arm, gpu):
            log = (logs / (arm + '.log')).open('a')
            handles.append(log)
            cmd = [sys.executable, '-u', str(ROOT / 'scripts/experiments/run_reranker_capacity_full.py'),
                   'worker', '--output', str(out), '--arm', arm, '--device', 'cuda:0']
            child = subprocess.Popen(cmd, cwd=ROOT, env={**env, 'CUDA_VISIBLE_DEVICES': str(gpu)},
                                     stdout=log, stderr=subprocess.STDOUT)
            children[arm] = child
            state['workers'][arm] = {'pid': child.pid, 'physical_gpu': gpu, 'started_unix': time.time()}
            print('started', arm, 'GPU', gpu, 'pid', child.pid, flush=True)
            save()

        try:
            launch('8B', 0)
            launch('4B', 1)
            while children:
                for arm, child in list(children.items()):
                    rc = child.poll()
                    if rc is None:
                        continue
                    state['workers'][arm].update(exit_code=rc, finished_unix=time.time())
                    del children[arm]
                    if rc:
                        raise RuntimeError(f'{arm} exited with {rc}; inspect logs/{arm}.log')
                    records = list((out / 'arms' / arm / 'records').glob('*.json'))
                    if len(records) != 2294:
                        raise RuntimeError(f'{arm} exited with {len(records)} of2294 checkpoints')
                    print('completed scoring', arm, flush=True)
                save()
                if children:
                    time.sleep(10)
            state['stage'] = 'auditing'
            save()
            with (logs / 'analysis.log').open('a') as log:
                subprocess.run([sys.executable, '-u',
                                str(ROOT / 'scripts/analysis/analyze_reranker_capacity_full.py'),
                                '--output', str(out)], cwd=ROOT, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            audit = read(out / 'analysis' / 'independent_audit.json')
            if audit['status'] != 'passed':
                raise RuntimeError('Final independent audit did not pass')
            state.update(stage='completed', finished_unix=time.time(), report='analysis/report.md')
            save()
            print('completed and audited', out / 'analysis/report.md', flush=True)
        except BaseException:
            state.update(stage='failed', error=traceback.format_exc())
            for child in children.values():
                if child.poll() is None:
                    child.terminate()
            for child in children.values():
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            save()
            raise
        finally:
            for log in handles:
                log.close()


if __name__ == '__main__':
    main()
