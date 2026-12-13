"""Repeat matched size contrasts without treating repeat predictions as independent observations."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src'))
from scripts.compare_polar_scale import compare_runs
from scripts.eval_polar_scale import groups, SPLIT, LOGS, digest
from scripts.train_polar_scale import read_pool


def aggregate(repeats, holdout):
    result = {}
    for cohort, indices in groups(holdout).items():
        summary = {}
        for size in repeats[0]:
            summaries = [run[size]['results'][cohort] for run in repeats]
            metrics = {}
            for k in ('full_top1','full_top4','raw_first_correct','raw_exact','joint_top1','top1_ece','brier','mean_decode_ms'):
                values = [s[k] for s in summaries]
                metrics[k] = {'by_seed':values,'mean':statistics.mean(values),'sd':statistics.stdev(values)}
            votes = Counter(sum(r[size]['rows'][i]['full']==1 for r in repeats) for i in indices)
            summary[size] = {'n':len(indices), 'n_edits':summaries[0]['supported'],
                             'correct_seed_count_histogram':dict(votes), **metrics}
        result[cohort] = summary
    return result


def plot_summary(scores, core, total):
    """Show mean accuracy and the observed training-seed range without pooling repeated questions."""
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="485" viewBox="0 0 960 485">',
           '<title>三次训练的完整产物首选命中率</title>',
           '<rect width="960" height="485" fill="#f8fafc" rx="15"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#122c39">',
           '<text x="30" y="41" font-size="23" font-weight="bold">完整产物 Top-1 命中率</text>',
           '<text x="30" y="70" font-size="15">横线表示三个种子中最低和最高的命中率，圆点表示均值。各组使用同一刻度。</text>']
    names=[('all','全部题目'),('scaffold','留出骨架'),('family','留出反应族'),('both','双重留出')]
    experiments=[(core,f'核心 {core:,}','#556879'),(total,f'全量 {total:,}','#b55321'),('balanced','全量加权','#007c73')]
    for j,(_,caption,color) in enumerate(experiments):
        x=220+j*210
        parts.append(f'<circle cx="{x}" cy="108" r="6" fill="{color}"/><text x="{x+14}" y="114" font-size="16">{caption}</text>')
    for tick in range(0,61,10):
        x=208+tick*11
        parts.append(f'<path d="M{x} 135V442" stroke="#d6e1e5"/><text x="{x}" y="466" font-size="14" text-anchor="middle">{tick}%</text>')
    for row,(name,caption) in enumerate(names):
        cohort=scores[name]
        y=171+row*77
        parts.append(f'<text x="30" y="{y}" font-size="17">{caption}</text><text x="30" y="{y+20}" font-size="13" fill="#516575">{cohort[core]["n"]} 题</text>')
        for j,(key,_,color) in enumerate(experiments):
            s=cohort[key]
            values=[100*v/s['n'] for v in s['full_top1']['by_seed']]
            avg=statistics.mean(values)
            line=y-17+j*20
            a,b,c=[208+11*f for f in (min(values),max(values),avg)]
            parts.append(f'<path d="M{a:.1f} {line}H{b:.1f}" stroke="{color}" stroke-width="3" stroke-linecap="round"/><circle cx="{c:.1f}" cy="{line}" r="5" fill="{color}"/><text x="{b+10:.1f}" y="{line+5}" font-size="14" fill="{color}">{avg:.2f}%</text>')
    return '\n'.join(parts+['</g></svg>'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, nargs='+', default=[42,7,123])
    p.add_argument('--balance', action='store_true', help='Include the full-data frequency ablation for each seed')
    p.add_argument('--plot',help='Optional SVG path for the three repeated contrasts')
    p.add_argument('--output', default='data/rsi_logs/polar_scale_seeds.json')
    args=p.parse_args()
    if args.plot and (not args.balance or len(args.seeds)!=3 or not args.plot.endswith('.svg')):
        p.error('The chart requires --balance, three different seeds and an SVG target')
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds)<2:
        p.error('Provide at least two different seeds')
    data,core=read_pool()
    sizes=[core,1500,len(data)]
    frozen=json.loads(SPLIT.read_text(encoding='utf8'))
    runs=[]
    common=None
    for seed in args.seeds:
        reports={}
        for size,balanced in [(n,False) for n in sizes] + ([(len(data),True)] if args.balance else []):
            tag=f'n{size}_h64_s{seed}' + ('_balanced' if balanced else '')
            report=json.loads((LOGS/'polar_scale'/f'{tag}.json').read_text(encoding='utf8'))
            model=report['training']
            if model['arguments'].get('balance',False) != balanced:
                raise ValueError('Incorrect weighting condition')
            settings={k:v for k,v in model['arguments'].items() if k not in ('sizes','seed','balance')}
            settings.update(width=report['evaluation']['width'],threads=report['evaluation']['threads'])
            if common is None:
                common=settings
            if (settings!=common or model['tag']!=tag or model['split_sha256']!=digest(SPLIT) or
                    model['train_size']!=size or model['arguments']['seed']!=seed):
                raise ValueError('Unmatched experiments')
            reports['balanced' if balanced else size]=report
        compare_runs(reports,frozen)
        runs.append(reports)
    scores=aggregate(runs,frozen['holdout'])
    paired = {}
    if args.balance:
        for name,indices in groups(frozen['holdout']).items():
            paired[name] = {}
            for n in (core,len(data)):
                wins,losses = [],[]
                for run in runs:
                    changes = Counter(int(run['balanced']['rows'][i]['full']==1)-int(run[n]['rows'][i]['full']==1) for i in indices)
                    wins.append(changes[1])
                    losses.append(changes[-1])
                paired[name][n] = {'wins':wins, 'losses':losses}
    distribution={}
    for n in (500,core,1500,5000,10000,25000,len(data)):
        rows=data[:n]
        dist=Counter(r['signature'] for r in rows)
        distribution[n]={'signatures':len(dist),'scaffolds':len({r['scaffold'] for r in rows}),
                         'top_10_share':sum(x[1] for x in dist.most_common(10))/n,
                         'sources':dict(Counter(r['source'] for r in rows))}
    record={'arguments':vars(args),'common':common,'results':scores,'paired_balance':paired,'train_distribution':distribution,
            'split_sha256':digest(SPLIT)}
    for k,v in scores.items():
        print(k,[(n,s['full_top1']['by_seed'],s['full_top4']['by_seed'],round(s['top1_ece']['mean'],4)) for n,s in v.items()])
    (ROOT/args.output).write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf8')
    if args.plot:
        (ROOT/args.plot).write_text(plot_summary(scores,core,len(data)),encoding='utf8')


if __name__=='__main__':
    main()
