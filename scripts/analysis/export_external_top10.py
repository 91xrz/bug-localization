"""Write the editable Chinese comparison workbook from the checked result tables."""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import xlsxwriter

ROOT = Path(__file__).resolve().parents[2]
NAMES = {'E5': 'HyRER ABC · E5', 'BLRanker': 'BLRanker · S3', 'CoSIL': 'CoSIL / IGSIL'}
VIEWS = {
    'native10': ('本地方法总表', 'CoSIL 和 Agentless 重新推理至十个文件。LocAgent 新增 GHRB 双轨迹实验，优先追加工具中出现的文件。保留失败和短名单。'),
    'equal10': ('混合十项对照', '从本地方法总表出发，仅对非空且不足十个文件的排名按 BM25 追加。最后一列是实际再次追加的报告数。'),
    'distinct10': ('模型返回十项', 'CoSIL、Agentless 以及 GHRB 的 LocAgent 用各自模型续选至十项。其余方法沿用失败补跑后的真实长度。'),
    'expanded': ('首次请求十项', 'CoSIL 的两轮预测、Agentless 的文件选择和 GHRB 的 LocAgent 轨迹均请求十项。包括失败补跑，去重后可能不足十项。'),
    'own10': ('保留原顺序', '保留补跑后的每个名次，依次追加本方法可核对的候选。无足够候选时保留实际长度。'),
    'recovered': ('失败补跑后', '只补跑失败项，保留全部成功预测。GHRB 的 LocAgent 首次适配就请求十项，其他方法沿用历史设置。'),
    'original': ('原预算', 'CoSIL 至多五项，Agentless 两路各取三项。GHRB 的 LocAgent 为此次新跑的双轨迹首次结果，尚未补跑失败项。'),
    'bm25_tail': ('追加 BM25', '长度敏感性分析。仅向非空成功排名追加同报告 BM25 的未选文件。该页为混合方法成绩。'),
    'vote10_original': ('原预算重投票', '沿用原预算两路输出，原失败仍计零。'),
    'vote10': ('补跑后重投票', '沿用补跑后的两路输出，各取十项后重新投票。'),
    'append_vote10': ('仅追加旧候选', '保留补跑后顺序，按扩大投票后的顺序追加候选。'),
    'depth_change': ('深度变化', ''),
    'locagent_depth': ('LocAgent 深度', '')
}
DATASETS = {'swe': 'SWE-bench  ·  Python  /  1,294 条', 'ghrb': 'GHRB  ·  Java  /  134 条'}
FIELDS = [('method', '文件级方法', 22), ('failed_by_seed', '失败数', 11), ('mean_files', '平均长度', 12),
          ('full10', '满十率', 12), ('MAP@5', 'MAP@5', 14), ('MAP@10', 'MAP@10', 14),
          ('MRR@10', 'MRR@10', 14), ('Top1', 'Top1', 12), ('Top5', 'Top5', 12), ('Top10', 'Top10', 12),
          ('Recall@10', 'Recall@10', 14), ('first_hit_6_to_10', '首次命中 6–10', 17)]


def source(folder, name):
    with (folder / name).open(newline='') as file:
        return list(csv.DictReader(file))


def export(folder):
    rows = source(folder, 'summary.csv')
    book = xlsxwriter.Workbook(folder / 'comparison.xlsx', {'strings_to_urls': False})
    book.set_properties({'title': '本地文件级定位对照与输出深度', 'created': datetime(2026, 12, 22)})

    def style(**kwargs):
        return book.add_format(dict({'font_name': 'Microsoft YaHei', 'font_size': 10, 'valign': 'vcenter',
                                     'font_color': '#20364B', 'align': 'center'}, **kwargs))

    title = style(font_size=15, font_color='white', bg_color='#12324B', bold=True, indent=1, align='left')
    note = style(font_color='#3F5C70', bg_color='#EFF4F7', align='left', indent=1, text_wrap=True)
    group = style(bg_color='#D9E8F0', bold=True, align='left', indent=1)
    header = style(font_color='white', bg_color='#166D76', bold=True)
    fmt = {}

    def sheet(name, heading, subtitle, fields, *, multipage=False):
        ws = book.add_worksheet(name)
        ws.hide_gridlines(2)
        ws.set_zoom(85)
        ws.set_landscape()
        ws.set_paper(9)
        ws.fit_to_pages(1, 0 if multipage else 1)
        ws.set_margins(.25, .25, .4, .35)
        ws.freeze_panes(3, 1)
        ws.set_tab_color('#166D76' if len(book.worksheets()) <= 2 else '#71909D')
        for i, (_, _, width) in enumerate(fields):
            ws.set_column(i, i, width)
        ws.merge_range(0, 0, 0, len(fields)-1, heading, title)
        ws.set_row(0, 36)
        ws.merge_range(1, 0, 1, len(fields)-1, subtitle, note)
        ws.set_row(1, 30)
        ws.write_row(2, 0, [f[1] for f in fields], header)
        ws.set_row(2, 26)
        return ws

    def body(ws, i, row, fields, wrap=False):
        baseline = row.get('method') in ('E5', 'BLRanker')
        ws.set_row(i, 52 if wrap else 23)
        for col, (k, label, _) in enumerate(fields):
            value = row[k]
            if k in ('method', 'left', 'right', 'baseline'):
                value = NAMES.get(value, value)
            if k == 'view':
                value = VIEWS[value][0]
            number = {'mean_files': '0.00', 'full10_by_seed': '#,##0', 'calls': '#,##0', 'completion_tokens': '#,##0',
                      'prompt_tokens': '#,##0', 'extra_calls': '#,##0', 'n': '#,##0', 'used_bm25': '0',
                      'wins': '0', 'ties': '0', 'losses': '0'}.get(k)
            if k.startswith(('MAP', 'MRR', 'p_', 'delta', 'ci_')) or '_MAP' in k or k.endswith('_AP10'):
                number = '0.000000'
            if k in ('position', 'repairs_calls', 'extensions_calls', 'recovered_files', 'from_tools',
                     'from_extension', 'gold_count', 'ranking_files', 'eligible_gold'):
                number = '0'
            if k == 'mean_depth':
                number = '0.00'
            if k == 'full10' or k.startswith(('Top', 'Recall', 'first_hit')) or k.endswith('_hit'):
                number = '0.00%'
            if k == 'delta_hit_pp':
                number = '+0.00;-0.00;0.00'
            if k == 'delta_MAP':
                number = '+0.000000;-0.000000;0.000000'
            bg = ('#DFF2ED' if baseline else '#F0F5F8' if i % 2 else '#FFFFFF')
            bold = k == 'MAP@10' or col == 0
            align = 'left' if wrap or col == 0 else 'center'
            key = bg, bold, number, align, wrap
            if key not in fmt:
                fmt[key] = style(bg_color=bg, bold=bold, num_format=number or 'General', align=align,
                                 indent=int(align == 'left'), text_wrap=wrap)
            ws.write(i, col, float(value) if number else value, fmt[key])

    def changes():
        fields = [('method', '文件级方法', 22), ('old_MAP', '原 MAP', 13), ('retry_MAP', '补跑 MAP', 14),
                  ('mean_files', '补跑长度', 12), ('full10', '补跑满十率', 14), ('own_MAP', '保序 MAP', 14),
                  ('MAP@10', '调整后 MAP', 15), ('delta_MAP', 'ΔMAP', 14), ('Top10_old', '补跑 Top10', 14),
                  ('Top10', '调整后 Top10', 16), ('delta_hit_pp', '变化百分点', 15)]
        ws = sheet('修正前后', '输出深度调整前后   /   失败补跑与增加候选分开计算',
                   '所有 MAP 均按前十评测。保序只在补跑名单末尾追加自身候选。调整后取自本地方法总表，变化量相对补跑结果计算。', fields)
        values = {(r['dataset'], r['view'], r['method']): r for r in rows}
        i = 3
        for ds, label in DATASETS.items():
            ws.merge_range(i, 0, i, len(fields)-1, label, group)
            ws.set_row(i, 26)
            i += 1
            for (dataset, view, method), after in values.items():
                if dataset != ds or view != 'native10':
                    continue
                before = values[ds, 'recovered', method]
                change = dict(method=method, old_MAP=values[ds, 'original', method]['MAP@10'],
                              retry_MAP=before['MAP@10'], mean_files=before['mean_files'], full10=before['full10'],
                              own_MAP=values[ds, 'own10', method]['MAP@10'], Top10_old=before['Top10'],
                              Top10=after['Top10'], delta_MAP=float(after['MAP@10']) - float(before['MAP@10']),
                              delta_hit_pp=100*(float(after['Top10']) - float(before['Top10'])))
                change['MAP@10'] = after['MAP@10']
                body(ws, i, change, fields)
                i += 1

    for view in ('native10', 'distinct10', 'own10', 'equal10', 'expanded', 'recovered', 'original', 'bm25_tail'):
        if view == 'distinct10':
            changes()
        name, intro = VIEWS[view]
        fields = FIELDS + ([('used_bm25', 'BM25 追加数', 15)] if view in ('equal10', 'bm25_tail') else [])
        ws = sheet(name, '文件级缺陷定位   /   ' + name, intro, fields)
        i = 3
        for dataset, label in DATASETS.items():
            ws.merge_range(i, 0, i, len(fields)-1, label, group)
            ws.set_row(i, 26)
            i += 1
            for row in rows:
                if row['dataset'] == dataset and row['view'] == view:
                    body(ws, i, row, fields)
                    i += 1
        for text in ('浅绿色为两套本地基线。失败按零分计入，平均长度按前十个唯一文件计算。满十率的分母为全部报告。',
                     'SWE 的 GenLoc 先按种子 42 和 43 分别评分，再求均值。末列表示第 6 至第 10 名才首次命中的报告比例。'):
            ws.merge_range(i, 0, i, len(fields)-1, text, note)
            ws.set_row(i, 23)
            i += 1

    fields = [('view', '投票与生成设置', 24)] + FIELDS[1:]
    ws = sheet('Agentless 分解', 'Agentless   /   只改变合并深度会怎样',
               '按照原预算、补跑和十文件版分组。重投票会改变前几名，仅追加旧候选保持原有名次。', fields)
    i = 3
    for ds, label in DATASETS.items():
        ws.merge_range(i, 0, i, len(fields)-1, label, group)
        ws.set_row(i, 26)
        i += 1
        for view in ('original', 'vote10_original', 'recovered', 'vote10', 'append_vote10', 'expanded',
                     'distinct10', 'own10'):
            row = next(r for r in rows if r['dataset'] == ds and r['method'] == 'Agentless' and r['view'] == view)
            body(ws, i, row, fields)
            i += 1

    loc = source(folder, 'locagent-ghrb.csv')
    fields = [('label', '实验阶段 / Java 项目', 39), ('n', '报告数', 10),
              ('mean_files', '平均长度', 12), ('full10', '满十率', 11),
              ('MAP@10', 'MAP@10', 14), ('MRR@10', 'MRR@10', 14), ('Top1', 'Top1', 11),
              ('Top5', 'Top5', 11), ('Top10', 'Top10', 11), ('Recall@10', 'Recall@10', 13),
              ('base_MAP', 'S3 MAP', 14), ('abc_MAP', 'ABC MAP', 14)]
    ws = sheet('LocAgent Java', 'LocAgent   /   GHRB 的两条定位轨迹与十文件对照',
               '前两行分离失败补跑的影响。后两行从同一份双轨迹排名分别追加候选，均保留已有名次。右侧两列为同一批报告的基线 MAP@10。', fields)
    overall = {(r['method'], r['view']): r for r in rows if r['dataset'] == 'ghrb'}
    stages = [('original', '双轨迹直接融合'), ('recovered', '仅补跑失败轨迹'),
              ('distinct10', '保序追加 · 模型续选'), ('native10', '保序追加 · 工具优先（总表）')]
    for i, (view, label) in enumerate(stages, 3):
        body(ws, i, dict(overall['LocAgent', view], label=label, base_MAP=overall['BLRanker', view]['MAP@10'],
                         abc_MAP=overall['E5', view]['MAP@10']), fields)
    projects = {(r['method'], r['repository']): r for r in source(folder, 'projects.csv')
                if r['dataset'] == 'ghrb' and r['view'] == 'native10'}
    repos = sorted((repo for method, repo in projects if method == 'LocAgent'),
                   key=lambda repo: (-int(projects['LocAgent', repo]['n']), repo))
    if len(loc) != 134 or len(repos) != 16 or sum(int(projects['LocAgent', r]['n']) for r in repos) != len(loc):
        raise ValueError('Incomplete GHRB LocAgent comparison')
    ws.merge_range(7, 0, 7, len(fields)-1, '总表按项目拆分   /   按报告数排序，单例项目只作描述', group)
    ws.set_row(7, 24)
    for i, repo in enumerate(repos, 8):
        body(ws, i, dict(projects['LocAgent', repo], label=repo, base_MAP=projects['BLRanker', repo]['MAP@10'],
                         abc_MAP=projects['E5', repo]['MAP@10']), fields)
    repaired = sum(int(r['repairs_calls']) > 0 for r in loc)
    tool_files = sum(int(r['from_tools']) for r in loc)
    extra_files = sum(int(r['from_extension']) for r in loc)
    ws.merge_range(24, 0, 24, len(fields)-1, f'共 {repaired} 条报告触发轨迹补跑。总表从工具记录追加 {tool_files} 个文件，'
                   f'再从模型续选追加 {extra_files} 个文件。每条报告单独去重，详情见「LocAgent 明细」。', note)
    ws.set_row(24, 27)

    fields = [('position', '序号', 8), ('issue_id', '报告', 46), ('calls', '总请求', 10),
              ('repairs_calls', '补跑请求', 11), ('extensions_calls', '续选请求', 11),
              ('recovered_files', '融合长度', 11), ('from_tools', '工具追加', 11), ('from_extension', '续选追加', 11),
              ('ranking_files', '总表长度', 11), ('eligible_gold', '可选标签', 11), ('gold_count', '全部标签', 11),
              ('ranking_hits', '总表命中名次', 19), ('ranking_AP10', '总表 AP', 14), ('continued_AP10', '模型续选 AP', 16)]
    ws = sheet('LocAgent 明细', 'LocAgent   /   GHRB 逐报告明细',
               '总请求含单独的模型续选对照。融合长度按补跑后结果统计。命中名次为空表示未命中。可选标签为候选中出现的修改文件数，AP@10 始终用全部标签作分母。', fields, multipage=True)
    for i, row in enumerate(loc, 3):
        body(ws, i, row, fields)
    ws.autofilter(2, 0, 2 + len(loc), len(fields)-1)
    ws.repeat_rows(0, 2)
    ws.freeze_panes(3, 2)

    fields = [('dataset', '数据集', 11), ('method', '方法', 20), ('view', '组别', 20), ('n', '报告数', 12),
              ('full10_by_seed', '满十条数', 13), ('calls', '新增请求', 14), ('extra_calls', '其中续选', 14),
              ('prompt_tokens', '输入 tokens', 19), ('completion_tokens', '输出 tokens', 19)]
    ws = sheet('新增推理', '三种方法的模型请求与词元用量',
               '每种方法的末行已包含前几行用量，不能相加。GHRB 的 LocAgent 原预算只含双轨迹，首次请求十项一行加入失败补跑，模型返回十项再加入续选。', fields)
    budget = [r for ds in DATASETS for name in ('CoSIL', 'Agentless', 'LocAgent') for r in rows
              if r['dataset'] == ds and r['method'] == name and
              ((name != 'LocAgent' and r['view'] in ('expanded', 'distinct10')) or
               (name == 'LocAgent' and ds == 'ghrb' and r['view'] in ('original', 'expanded', 'distinct10')))]
    for i, row in enumerate(budget, 3):
        body(ws, i, row, fields)
    fields = [('dataset', '数据集', 12), ('view', '组别', 19), ('baseline', '本地基线', 22),
              ('method', '外部方法', 21), ('seed', '外部种子', 12), ('n', '配对数', 11),
              ('mean_depth', '平均深度', 12), ('baseline_MAP', '基线 MAP', 15), ('method_MAP', '外部 MAP', 15),
              ('delta', '差值', 15), ('baseline_hit', '基线命中', 13), ('method_hit', '外部命中', 13),
              ('baseline_MAP_excluded', '基线减少量', 16)]
    ws = sheet('逐条等长', '同一报告   /   双方都只评较短的长度',
               '仅双方都有非空排名时计入，每条最多十项。减少量为同一子集上基线 MAP@10 减等长 MAP。GenLoc 按种子分列。', fields, multipage=True)
    matched = source(folder, 'matched.csv')
    for i, row in enumerate(matched, 3):
        body(ws, i, row, fields)
    ws.autofilter(2, 0, 2 + len(matched), len(fields)-1)
    ws.repeat_rows(0, 2)
    fields = [('method', '方法', 23), ('model', '模型或输入', 35), ('rule', '原输出与十文件版处理', 53),
              ('supplement', '保留原顺序时的候选来源', 49)]
    ws = sheet('方法口径', '本地适配范围与各列含义',
               '使用冻结测试清单和全部真实修改文件。各方法的训练、推理、路径过滤和追加预算存在差异。', fields)
    info = [
        ('BM25','报告正文与修复前文件','词项检索前十。','已有十项。'),
        ('CoSIL','Qwen2.5-Coder-7B Q4','文件初选与导入关系复核从前五改为前十。','新复核列表，随后是未重复的初选和必要的模型续选。'),
        ('Agentless','Qwen3-8B Q4 与 Embedding-0.6B','新文件选择与原向量检索各取前十，按出现次数稳定合并。','新投票列表和必要的模型续选。'),
        ('GenLoc','Qwen3-8B 与 CodeXEmbed-400M','提示已要求十项，工具探索后可能返回短名单。','该次运行保存的语义初排。'),
        ('BLAgent','Qwen3-8B 与 Embedding-0.6B','只重排前五，保留其后的初排文件。','原报告和改写查询的检索候选并集。'),
        ('RRL','Qwen2.5-Coder-7B Q4','改写、Lucene 检索、自审和路径校验，最多十项。','该次改写查询的 Lucene 检索列表。'),
        ('LocAgent · SWE','Qwen2.5-Coder-7B-CL Q4','两条轨迹按名次倒数融合。原提示建议约五项。','原成功报告先投影模块与实体。仍不足时融合历史工具返回的有效文件。'),
        ('LocAgent · GHRB','同一 7B-CL Q4 与 Java 依赖图','每条轨迹请求十个非测试 Java 文件。双轨迹均有效才按名次倒数融合。','保留融合名次，优先追加工具中出现的文件，再用模型续选。另列直接用模型续选的结果。'),
        ('BLRanker','单路 S3 与共享 E5','固定种子 20261203。','保持原排名。'),
        ('E5','双路 ABC 与共享 E5','固定种子 20261203。','保持原排名。')]
    for i, values in enumerate(info, 3):
        body(ws, i, dict(zip([f[0] for f in fields], values)), fields, wrap=True)

    fields = [('dataset', '数据集', 12), ('view', '组别', 20), ('left', '左项', 33), ('right', '右项', 27),
              ('delta_MAP10', 'ΔMAP@10', 15), ('ci_low', '95% 下限', 14), ('ci_high', '95% 上限', 14),
              ('wins', '胜', 9), ('ties', '平', 9), ('losses', '负', 9), ('p_holm', 'Holm p', 14)]
    ws = sheet('配对比较', '逐报告 AP@10 差值   /   左项减右项',
               '按项目分层配对自助抽样和双侧随机化各 20,000 次。基线比较每组七项做 Holm 校正。GHRB 的 LocAgent 两项深度变化单独校正。', fields, multipage=True)
    pairs = source(folder, 'paired.csv')
    for i, row in enumerate(pairs, 3):
        body(ws, i, row, fields)
    ws.autofilter(2, 0, 2 + len(pairs), len(fields)-1)
    ws.repeat_rows(0, 2)
    book.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT / 'docs/external-top10')
    export(parser.parse_args().folder)
