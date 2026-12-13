"""Lock the trajectory pilot before optimization. The signature is not a reaction taxonomy."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src'))
from scripts.polar_trajectory_data import WORK, LOGS, SOURCE, digest
from scripts.audit_split_isolation import run_audit

SPLIT = LOGS/'polar_steps_split.json'
AUDIT = LOGS/'audit_polar_steps.json'
PROTOCOL = dict(seed=2718, train=1500, validation=64, seeds=[42,7,123], epochs=20, patience=5,
                beam=8, depth=6, max_expanded=8, outputs=4, width=8, time_ms=200,
                groups={'both':96,'scaffold_only':32,'signature_only':32,'seen':32},
                primary='both',threshold_pp=3, max_ece_delta=0.02,max_brier_delta=0.01,max_p95_ratio=2,
                bootstrap_draws=5000, source='Mech-USPTO training shard only',
                family_proxy='multiset of signed atomic number pairs in the net edit')


def key(state):
    return '.'.join(sorted(set(state.split('.'))))


def read_rows(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f]


def group_of(row, scaffolds, signatures):
    return { (False,False):'both', (False,True):'scaffold_only', (True,False):'signature_only',
             (True,True):'seen'}[row['scaffold'] in scaffolds,row['signature'] in signatures]


def partition(rows, protocol):
    rng = random.Random(protocol['seed'])
    frequency = Counter(r['signature'] for r in rows)
    signatures = sorted(frequency)
    rng.shuffle(signatures)
    # Select entire signature groups by count only. Do not select examples based on model success.
    reserved = set()
    for sig in signatures:
        if frequency[sig] <= len(rows)*0.09:
            reserved.add(sig)
        if sum(frequency[s] for s in reserved) >= len(rows)*0.22:
            break
    order=list(rows)
    rng.shuffle(order)
    available=[r for r in order if r['signature'] not in reserved]
    n = protocol['train']
    train, dev = available[:n], available[n:n+protocol['validation']]
    if len(dev)!=protocol['validation']:
        raise ValueError('Not enough distinct training histories')
    used={r['id'] for r in train+dev}
    # A test scaffold cannot be a primary scaffold in any supervised state, including STOP.
    scaffolds={s for r in train+dev for s in r['all_scaffolds']}
    seen={r['signature'] for r in train+dev}
    cohorts={name:[] for name in protocol['groups']}
    for r in order:
        if r['id'] in used:
            continue
        name=group_of(r,scaffolds,seen)
        if len(cohorts[name]) < protocol['groups'][name]:
            cohorts[name].append(r)
    if {k:len(v) for k,v in cohorts.items()}!=protocol['groups']:
        raise ValueError('Underfilled cohorts: '+str({k:len(v) for k,v in cohorts.items()}))
    return {'train':train, 'dev':dev, **cohorts}


def stats(rows):
    return dict(n=len(rows), lengths=dict(Counter(len(r['steps']) for r in rows)),
                signatures=len({r['signature'] for r in rows}),scaffolds=len({r['scaffold'] for r in rows}),
                steps=sum(len(r['steps']) for r in rows))


def load_split():
    data=json.loads(SPLIT.read_text(encoding='utf8'))
    if (data['protocol']!=PROTOCOL or data['audit']!=digest(AUDIT) or data['audited_pool']!=digest(WORK/'train.jsonl')
            or data['cohort_hash']!=digest(WORK/'cohorts.json') or data['verification']['source']!=digest(SOURCE)):
        raise ValueError('Training or evaluation manifest changed')
    audit=json.loads(AUDIT.read_text(encoding='utf8'))
    if not audit['tier3_zero_leakage_ok'] or audit['tier1_vs_tier2_sub_key_overlaps']['polar_steps']:
        raise ValueError('Failed data isolation')
    cohorts=json.loads((WORK/'cohorts.json').read_text(encoding='utf8'))
    pool={(r['trajectory'][0],r['reactant_smiles']) for r in read_rows(WORK/'train.jsonl')}
    rows=[r for group in cohorts.values() for r in group]
    states=[key(s) for r in rows for s in r['states']]
    if len(states)!=len(set(states)) or not all((r['id'],s) in pool for r in rows for s in r['states']):
        raise ValueError('Unaudited or overlapping trajectory')
    known=cohorts['train']+cohorts['dev']
    scaffolds={s for r in known for s in r['all_scaffolds']}
    signatures={r['signature'] for r in known}
    for k,n in PROTOCOL['groups'].items():
        if len(cohorts[k])!=n or any(group_of(r,scaffolds,signatures)!=k for r in cohorts[k]):
            raise ValueError('Mismatched proxy group')
    return cohorts


def main():
    from scripts.polar_edit_data import scaffold_key
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    report=json.loads((WORK/'verify.json').read_text(encoding='utf8'))
    if digest(WORK/'verified.jsonl')!=report['sha256'] or digest(SOURCE)!=report['source']:
        raise ValueError('Unverified training records')
    rows=read_rows(WORK/'verified.jsonl')
    freq=Counter(key(s) for row in rows for s in row['states'])
    distinct=[r for r in rows if all(freq[key(s)]==1 for s in r['states'])]
    with (WORK/'candidates.jsonl').open('w',encoding='utf8') as f:
        for row in distinct:
            for j,s in enumerate(row['states']):
                f.write(json.dumps({'id':row['id']+'_'+str(j),'trajectory':[row['id']],'reactant_smiles':s})+'\n')
    status,audit=run_audit(polar_steps=True,prepare_polar=True)
    if status:
        raise ValueError('State isolation failed')
    allowed=Counter(r['trajectory'][0] for r in read_rows(WORK/'train.jsonl'))
    eligible=[r for r in distinct if allowed[r['id']]==len(r['states'])]
    for r in eligible:
        r['all_scaffolds']=sorted({scaffold_key(s) for s in r['states']})
    cohorts=partition(eligible,PROTOCOL)
    (WORK/'cohorts.json').write_text(json.dumps(cohorts,separators=(',',':')),encoding='utf8')
    manifest=dict(verification=report,duplicate_state_drops=len(rows)-len(distinct),eligible=len(eligible),
                  exclusions=audit['training_exclusions'],audited_pool=digest(WORK/'train.jsonl'),audit=digest(AUDIT),
                  cohort_hash=digest(WORK/'cohorts.json'),protocol=PROTOCOL,stats={k:stats(v) for k,v in cohorts.items()},
                  ids={k:[r['id'] for r in v] for k,v in cohorts.items()})
    SPLIT.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    load_split()
    print(manifest['stats'],manifest['exclusions'],len(eligible),flush=True)


if __name__=='__main__':
    main()
