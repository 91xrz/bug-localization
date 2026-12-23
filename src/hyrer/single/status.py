"""Write a resumable progress table from committed receipts, never from an ETA."""
from datetime import datetime
from hyrer.config import ROOT, read_json
from .common import EXP, WORK, RUN, SIZES, atomic

LOG=ROOT/'artifacts/logs'
MARKER='<!-- run-table -->'
END='<!-- run-table-end -->'


def count(directory):
    return sum(1 for p in directory.glob('[0-9]*.json.gz'))


def short(path):
    return str(path.relative_to(ROOT))


def refresh():
    logs=LOG
    lines=[MARKER,'## 执行进度','',
           '最近核对时间 '+datetime.now().astimezone().isoformat(timespec='seconds')+'。表中完成状态以写入完成凭据为准。下方历史记录反映各阶段当时的状态。','',
           '|任务|状态|已写入 / 计划|日志（artifacts/logs/）|产物目录|',
           '|---|---|---:|---|---|']
    def add(name,folder,log,total,done=None,n=None,detail='',waiting=False):
        complete=done or folder/'complete.json'
        if n is None:
            n=count(folder)
        flag=logs/(log+'.exit')
        if complete.exists():
            status='已完成'
            n=total
        elif waiting:
            status='待执行'
        elif flag.is_file() and flag.read_text().strip() not in ('','0'):
            status='中断，见日志'
        elif (WORK/'runs'/f'{log}.json').exists() and read_json(WORK/'runs'/f'{log}.json')['status']=='running':
            status='运行中'
        elif n:
            status='部分写入'
        else:
            status='待执行'
        lines.append(f'|{name}|{status}{detail}|{n} / {total}|`{log}.log`|`{short(folder)}/`|')
    add('清单核验',WORK/'inventory','inventory',sum(SIZES.values()))
    for split,n in SIZES.items():
        split_log=lambda group: group if (logs/(group+'.log')).exists() else f'{group}-{split}'
        files=WORK/'inventory'/f'files-{split}.json.gz'
        part=WORK/'chunks'/f'{split}.json'
        if part.exists():
            versions=read_json(part)['success']
            add('分块 '+split,WORK/'chunks',split_log('chunks'),versions,part,versions)
        elif files.exists():
            import re
            text=(logs/'chunks.log').read_text() if (logs/'chunks.log').exists() else ''
            points=re.findall(rf'^{split} (\d+) / (\d+) chunks',text,re.M)
            versions=int(points[-1][1]) if points else len(read_json(files))
            add('分块 '+split,WORK/'chunks',split_log('chunks'),versions,part,int(points[-1][0]) if points else 0)
        root=WORK/'retrieval/S3'/split
        add('S3 '+split,root,split_log('s3'),n,n=count(root/'inputs'))
        logfile='audit-dev' if split=='validation' else 'audit-s3'
        if (LOG/f'audit-S3-{split}.log').is_file():
            logfile=f'audit-S3-{split}'
        add('S3 逐块复核 '+split,WORK/'audit',logfile,n,
            WORK/'audit'/f'S3-{split}.json',n=0)
    add('外部原表导入',WORK/'external-reuse','external-reuse',13)
    add('路径过滤辅助核验（含 GenLoc 各种子）',WORK/'fairness','fairness',14,
        n=sum(1 for p in (WORK/'fairness').glob('*/*.json.gz')))
    for role in ('base','teacher'):
        folder=RUN/'supervision'/role
        add('共享监督 '+role,folder,'supervision',600)
    protocol=RUN/'supervision/protocol.json'
    add('文件对及校准尺度',protocol.parent,'supervision',1,protocol,n=int(protocol.exists()))
    add('文件对与尺度复核',WORK/'audit','audit-supervision',1,WORK/'audit/supervision.json',n=0)
    def training(name):
        folder=RUN/'models'/name
        progress=folder/'progress.json'
        n=sum(1 for _ in folder.glob('epoch*/training.json'))
        detail=''
        if progress.exists() and not (folder/'complete.json').exists():
            p=read_json(progress)
            detail=f"（第 {p['epoch']} 轮，最近保存 {p['processed']} 条）"
        add('训练 '+name,folder,'fit-'+name,3,n=n,detail=detail)
    for arm in ('E5','E1','E3'):
        for seed in EXP['seeds']:
            training(f'{arm}-{seed}')
    def inference(mode,split,name):
        label=f'{mode}-{split}-{name}'
        folder=RUN/'predictions'/mode/split/name
        add(label,folder,'eval-'+label,SIZES[split],n=count(folder/'cases'))
    inference('S3','validation',EXP['main'])
    add('开发集融合冻结',RUN/'selection','freeze',1,RUN/'selection/frozen.json',n=0)
    for name in ('A',*EXP['capacity'],*(f'{a}-{s}' for a in EXP['objectives'] for s in EXP['seeds'])):
        inference('S3','test',name)
    def index_progress(mode):
        target=WORK/'vectors'/mode/'test'
        add(mode+' 向量分片',target,'index-'+mode,1,n=int((target/'complete.json').exists()),
            detail=f'（已写 {count(target)} 个分片）')
        root=WORK/'retrieval'/mode/'test'
        add(mode+' 检索',root,'index-'+mode,1294,n=count(root/'inputs'),
            waiting=not (target/'complete.json').exists())
        add(mode+' 逐块复核',WORK/'audit','audit-'+mode+'-test',1294,WORK/'audit'/f'{mode}-test.json',n=0)
        inference(mode,'test',EXP['main'])
    for mode in ('S0','S1'):
        index_progress(mode)
    inference('S3','ghrb',EXP['main'])
    for rq in range(1,5):
        folder=ROOT/'results/blranker'/f'rq{rq}'
        add(f'RQ{rq} 表格与统计',folder,'analysis',1,WORK/'analysis'/f'rq{rq}.json',n=0)
    if (WORK/'ghrb-supplement').is_dir():
        from .ghrb_queue import EXTRA, GROUP
        for name in EXTRA:
            inference('S3','ghrb',name)
        add('GHRB 补充比较',ROOT/'results'/GROUP,'ghrb-analysis',1,WORK/GROUP/'complete.json',n=0)
    if (WORK/'s2-supplement').is_dir():
        index_progress('S2')
        add('S2 结构对照补充',ROOT/'results/s2-supplement','s2-analysis',1,
            WORK/'s2-supplement/complete.json',n=0)
    if (WORK/'rq3-supplement').is_dir():
        width=RUN/'rq3-supplement/joint'
        add('Joint 入围宽度',width,'rq3-width',SIZES['test'],n=count(width/'cases'))
        for seed in EXP['seeds']:
            training(f'NoScale-{seed}')
            inference('S3','test',f'NoScale-{seed}')
        for task,label in (('cached','七项组合、纯 Max 与开发集热力图'),
                           ('width-results','入围宽度与耗时'),('analysis','训练对照与统计复核')):
            add(label,ROOT/'results/rq3-supplement','rq3-'+task,1,
                WORK/'rq3-supplement'/f'{task}.json',n=0)
    lines.extend(['', '同一条目有部分写入但无完成凭据时，应先看对应日志和进程。训练保存最近一次优化器状态，每轮保存独立的适配器。','',END])
    status=ROOT/'EXPERIMENT_STATUS.md'
    old=status.read_text()
    if MARKER in old:
        old=old.split(MARKER)[0]+MARKER+old.split(END,1)[1]
    else:
        old=old.replace('## 2026-12-21 23:26 +08',MARKER+'\n\n## 2026-12-21 23:26 +08',1)
    atomic(status,old.replace(MARKER,'\n'.join(lines),1).encode())


if __name__=='__main__':
    refresh()
