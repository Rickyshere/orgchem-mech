"""Verified, intact Mech-USPTO trajectories. No products or atom maps enter input features."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import json
from multiprocessing import get_context
from pathlib import Path
import random
import sys

from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from scripts.build_polar_scale import arrow_labels, signature, digest
from scripts.polar_edit_data import _project_maps, _read_mapped, scaffold_key
from orgchem_mech.chem.polar_edit_graph import canonical, make_graph, materialize, replay_molecule, MAX_EDITS

WORK = ROOT / 'out/tmp/polar_steps'
LOGS = ROOT / 'data/rsi_logs'
SOURCE = ROOT / 'data/external/open_100k/mech_uspto_31k_train.parquet'


class InvalidTrace(ValueError):
    pass


def require(valid, reason):
    if not valid:
        raise InvalidTrace(reason)


def step_labels(raw, graph):
    lhs, text = raw.split('|')
    mol = _read_mapped(lhs)
    require(mol is not None, 'invalid_lhs')
    labels = [a.GetAtomMapNum() for a in mol.GetAtoms() if a.GetAtomMapNum()]
    require(len(labels) == len(set(labels)), 'duplicated_map')
    require(all(a.GetNeighbors()[0].GetAtomMapNum() for a in mol.GetAtoms()
                if a.GetAtomMapNum() and a.GetAtomicNum() == 1 and a.GetDegree()), 'unmapped_h_parent')
    idx = _project_maps(mol, graph)
    require(idx and all(k in idx for k in labels) and len({idx[k] for k in labels}) == len(labels), 'projection')
    changes, charge = arrow_labels(text)
    edges = sorted((*sorted((idx[a],idx[b])),v) for (a,b),v in changes.items() if v)
    charges = sorted((idx[i],v) for i,v in charge.items() if v)
    require(0 < len(edges) <= MAX_EDITS and all(abs(v)==1 for *_,v in edges+charges), 'step_range')
    # Each transfer labels the atom losing ownership and the atom gaining it.
    # A concerted group stays one supervised transition, with multiple directed pairs.
    transfers = []
    for token in text.split(';'):
        src,dst = ast.literal_eval(token.strip())
        if isinstance(src,tuple):
            a,b = src
            src = b if dst==a else a
        transfers.append((idx[src],idx[dst]))
    return {'b':edges, 'q':charges, 'pairs':sorted(set(transfers))}


def initial_nodes(graph):
    # Equivalent protium atoms are exchangeable on a single parent only.
    indices = {a:i for i,a in enumerate(graph.nodes)}
    by_parent = {a.GetNeighbors()[0].GetIdx():indices[a.GetIdx()] for a in graph.mol.GetAtoms()
                 if a.GetIdx() in indices and a.GetAtomicNum()==1 and not a.GetIsotope() and a.GetDegree()==1}
    for atom in graph.mol.GetAtoms():
        if atom.GetIdx() not in indices:
            indices[atom.GetIdx()] = by_parent[atom.GetNeighbors()[0].GetIdx()]
    return indices


def net_labels(initial, bonds, charges, final):
    edits = sorted((*k,v) for k,v in bonds.items() if v)
    q = sorted((i,v) for i,v in charges.items() if v)
    require(0 < len(edits) <= MAX_EDITS and all(abs(v)==1 for *_,v in edits+q)
            and all(i<j for i,j,v in edits), 'net_range')
    require(materialize(initial, edits, q, counts=Counter()) == final, 'net_replay')
    return {'b':edits, 'q':q}


def verify(rows):
    rows = sorted(rows,key=lambda r:r['step_idx_forward'])
    require(all(r['split']=='train' and r['rxn_idx']==rows[0]['rxn_idx'] for r in rows), 'source_or_split')
    require(all(r['step_idx_forward']==k and r['rxn_length']==len(rows) and r['step_idx_retro']==len(rows)-k-1
                for k,r in enumerate(rows)), 'incomplete')
    require(len(rows)<=6, 'over_depth')
    previous = None
    states, steps, bonds, charges = [], [], Counter(), Counter()
    for r in rows:
        g = make_graph(r['elem_reac_equ'])
        if previous is None:
            initial = g
            origin = initial_nodes(g)
        else:
            require(g.smiles==states[-1], 'discontinuity')
            mapping = previous.GetSubstructMatch(g.mol)
            require(len(mapping)==previous.GetNumAtoms()==g.mol.GetNumAtoms(),'atom_tracking')
            origin = {i:origin[j] for i,j in enumerate(mapping)}
        if not states:
            states.append(g.smiles)
        labels = step_labels(r['mech_smi_equ'],g)
        counts = Counter()
        previous = replay_molecule(g,labels['b'],labels['q'],counts=counts)
        if previous is None:
            raise InvalidTrace('step_'+next(iter(counts)))
        product = canonical(previous)
        require(product==canonical(Chem.MolFromSmiles(r['elem_prod_equ'])), 'step_replay')
        require(product not in states, 'cyclic')
        nodes = [origin[i] for i in g.nodes]
        for i,j,v in labels['b']:
            bonds[tuple(sorted((nodes[i],nodes[j])))] += v
        for i,v in labels['q']:
            charges[nodes[i]] += v
        steps.append(labels)
        states.append(product)
    require(all(r['rxn_prod_equ']==rows[-1]['rxn_prod_equ'] for r in rows)
            and states[-1]==canonical(Chem.MolFromSmiles(rows[-1]['rxn_prod_equ'])), 'terminal_mismatch')
    make_graph(states[-1])  # STOP is supervised only at a valid, confirmed terminal state.
    net = net_labels(initial,bonds,charges,states[-1])
    return {'id':'MECH_'+str(rows[0]['rxn_idx']), 'states':states, 'steps':steps, 'net':net,
            'scaffold':scaffold_key(states[0]), 'signature':signature(initial,net['b'])}


def process(rows):
    RDLogger.DisableLog('rdApp.*')
    try:
        return verify(rows)
    except InvalidTrace as e:
        return str(e)
    except (KeyError,ValueError,RuntimeError,SyntaxError,IndexError) as e:
        return 'error_'+type(e).__name__+':'+str(e).splitlines()[0][:90]


def source_groups():
    import pyarrow.parquet as pq
    rows = defaultdict(list)
    columns = ['split','rxn_idx','step_idx_retro','step_idx_forward','rxn_length','mech_smi_equ',
               'elem_reac_equ','elem_prod_equ','rxn_prod_equ']
    for batch in pq.ParquetFile(SOURCE).iter_batches(2048,columns=columns):
        for row in batch.to_pylist():
            rows[row['rxn_idx']].append(row)
    return list(rows.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--sample',type=int,default=6400)
    parser.add_argument('--seed',type=int,default=2718)
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    groups = source_groups()
    random.Random(args.seed).shuffle(groups)
    counts = Counter()
    path = WORK/'verified.jsonl'
    with get_context('spawn').Pool(args.workers) as pool, path.open('w',encoding='utf8') as f:
        for i,row in enumerate(pool.imap(process,groups[:args.sample],chunksize=16),1):
            if isinstance(row,str):
                counts[row]+=1
            else:
                f.write(json.dumps(row,separators=(',',':'))+'\n')
                counts['verified']+=1
            if i%1600==0:
                print(i, counts, flush=True)
    result = {'arguments':vars(args),'source':digest(SOURCE),'trajectories':len(groups),'rows':sum(map(len,groups)),
              'not_sampled':len(groups)-counts.total(),'counts':counts, 'sha256':digest(path)}
    (WORK/'verify.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result)


if __name__=='__main__':
    main()
