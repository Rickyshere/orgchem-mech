"""Pack a replay-checked, training-only subset of the combined V5 corpus for scaling studies."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from orgchem_mech.chem.polar_edit_graph import MAX_EDITS, canonical, make_graph, materialize
from scripts.polar_edit_data import _project_maps, _read_mapped, scaffold_key

CORPUS = ROOT / 'data/splits/l4_v5_100k_corpus.jsonl'
WORK = ROOT / 'out/tmp/polar_scale'
PARQUET = ROOT / 'data/external/open_100k'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def arrow_labels(text):
    changes, charge = Counter(), Counter()
    for token in text.split(';'):
        src, dst = ast.literal_eval(token.strip())
        if not isinstance(dst, int) or dst <= 0:
            raise ValueError('Invalid destination')
        if isinstance(src, int):
            donor = src
            changes[tuple(sorted((src, dst)))] += 1
        else:
            a, b = src
            changes[tuple(sorted((a, b)))] -= 1
            if dst in (a, b):
                donor = b if dst == a else a
            else:
                # Ordered source bond (a,b) transfers its electrons to (b,dst).
                donor = a
                changes[tuple(sorted((b, dst)))] += 1
        charge[donor] += 1
        charge[dst] -= 1
    return changes, charge


def mapped_labels(left, right):
    def atoms(m):
        return {a.GetAtomMapNum(): a.GetAtomicNum() for a in m.GetAtoms() if a.GetAtomMapNum()}
    if atoms(left) != atoms(right):
        return None
    changes, charge = Counter(), Counter()
    for sign, mol in ((-1, left), (1, right)):
        for a in mol.GetAtoms():
            if a.GetAtomMapNum():
                charge[a.GetAtomMapNum()] += sign * a.GetFormalCharge()
        for b in mol.GetBonds():
            u, v = b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()
            if u and v:
                changes[tuple(sorted((u, v)))] += sign * b.GetBondTypeAsDouble()
    return changes, charge


def signature(graph, edits):
    """Coarse signed element-pair multiset, shared across sources without taxonomy labels."""
    def number(i):
        return graph.mol.GetAtomWithIdx(graph.nodes[i]).GetAtomicNum()
    return ';'.join(sorted(f'{v:+d}/{min(number(i),number(j))}/{max(number(i),number(j))}' for i,j,v in edits))


def encode(graph, edits, charges):
    # One byte per pair instead of a 12-column float matrix, plus the ordinary node matrix.
    n = len(graph.nodes)
    order = graph.edges[:, :5].argmax(1)
    if not np.all(graph.edges[:, :5].sum(1) == 1):
        raise ValueError('Unsupported bond type')
    distance = graph.edges[:, 5:].argmax(1)
    distance[graph.edges[:, -1] == 1] = 6
    pair = (order + 5 * distance).astype(np.uint8)
    q = np.zeros(n, dtype=np.uint8)
    for i,j,v in edits:
        k = i * (2*n - i - 1) // 2 + j - i - 1
        pair[k] += 35 if v < 0 else 70
    for i,v in charges:
        q[i] = 1 if v < 0 else 2
    return graph.x.tobytes() + q.tobytes() + pair.tobytes()


def process(item):
    source, key, raw, target, groups = item
    if target is None:
        lhs, rhs = raw.split('>>')
        right = _read_mapped(rhs)
        if right is None:
            return 'invalid_product'
        target = canonical(right)
    else:
        lhs, arrows = raw.split('|', 1)
        right = None
    left = _read_mapped(lhs)
    if left is None:
        return 'invalid_reactant'
    labels = [a.GetAtomMapNum() for a in left.GetAtoms() if a.GetAtomMapNum()]
    if len(set(labels)) != len(labels) or len(labels) < 2:
        return 'mapping'
    if any(a.GetAtomicNum() == 1 and a.GetDegree() and not a.GetNeighbors()[0].GetAtomMapNum()
           for a in left.GetAtoms() if a.GetAtomMapNum()):
        return 'unmapped_h_parent'
    if right is None:
        changes, charge = arrow_labels(arrows)
    else:
        mapped = mapped_labels(left, right)
        if mapped is None:
            return 'partial_mapping'
        changes, charge = mapped
    changes = {p:v for p,v in changes.items() if v}
    if not 1 <= len(changes) <= MAX_EDITS or any(abs(v) != 1 for v in changes.values()):
        return 'edit_range'
    if sum(charge.values()) or any(abs(v) > 1 for v in charge.values()):
        return 'charge_range'
    clean = canonical(left)
    if clean == target:
        return 'identity'
    if left.GetNumHeavyAtoms() > 96 or Chem.MolFromSmiles(clean).GetNumAtoms() > 96:
        return 'oversized'
    graph = make_graph(clean)
    idx = _project_maps(left, graph)
    if not idx or set(labels) - idx.keys():
        return 'projection'
    if any(i not in idx or j not in idx for i,j in changes) or any(i not in idx for i in charge):
        return 'unmapped_arrow'
    edits = sorted((*sorted((idx[i],idx[j])),int(v)) for (i,j),v in changes.items())
    charges = sorted((idx[i],v) for i,v in charge.items() if v)
    if any(i == j for i,j,v in edits) or len({(i,j) for i,j,v in edits}) != len(edits) or len(set(idx[i] for i in labels)) != len(labels):
        return 'collapsed_mapping'
    reasons = Counter()
    product = materialize(graph, edits, charges, counts=reasons)
    if not product:
        return next(iter(reasons))
    if product != target:
        m = Chem.MolFromSmiles(target)
        if not m or canonical(m) != product:
            return 'replay_mismatch'
    metadata = dict(id=key, source=source, reactant_smiles=graph.smiles, product=product,
                    trajectory=groups, scaffold=scaffold_key(graph.smiles), signature=signature(graph, edits),
                    n=len(graph.nodes), missing=graph.charge_missing)
    return metadata, encode(graph, edits, charges)


def tasks(counts):
    import pyarrow.parquet as pq
    matches = {}
    for source in ('mech_uspto_31k', 'pmechdb_elem'):
        file = PARQUET / f'{source}_train.parquet'
        for batch in pq.ParquetFile(file).iter_batches(4096, columns=['mech_smi_min', 'elem_prod_min', 'rxn_idx', 'split']):
            for r in batch.to_pylist():
                if r['split'] != 'train':
                    raise ValueError('Unexpected validation row in training shard')
                key = (source, r['mech_smi_min'])
                target, groups = matches.setdefault(key, (r['elem_prod_min'], []))
                if target != r['elem_prod_min']:
                    matches[key] = (None, groups)
                groups.append(f"{source}:{r['rxn_idx']}")
    with CORPUS.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            r = json.loads(line)
            source = r['source']
            counts[source]['input'] += 1
            key = f'V5_{line_no}'
            if source == 'synepd_polar':
                counts[source]['reserved_for_taxonomy'] += 1
                continue
            if r['fmt'] == 'arrow_smi':
                raw = r['mech_smi']
                target, groups = matches.get((source, raw), (None, []))
                if not target:
                    counts[source]['ambiguous_product' if groups else 'not_in_train'] += 1
                    continue
                yield source, key, raw, target, groups
            elif r['fmt'] == 'smirks':
                yield source, key, r['smirks'], None, [key]
            else:
                raise ValueError('Unknown V5 record')


def prepare(items):
    RDLogger.DisableLog('rdApp.*')
    results = []
    for item in items:
        try:
            result = process(item)
        except (RuntimeError, ValueError, SyntaxError, KeyError, IndexError) as exc:
            result = 'exception:' + type(exc).__name__ + ':' + str(exc).splitlines()[0][:100]
        results.append((item[0], result))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(Counter)
    start = time.perf_counter()
    from itertools import islice
    stream = tasks(counts)
    chunks = iter(lambda: tuple(islice(stream, 128)), ())
    with get_context('spawn').Pool(args.workers) as pool, (WORK/'index.jsonl').open('w', encoding='utf-8') as meta, (WORK/'graphs.bin').open('wb') as data:
        seen = 0
        for batch in pool.imap(prepare, chunks):
            for source, result in batch:
                if isinstance(result, str):
                    counts[source][result] += 1
                else:
                    row, binary = result
                    row['offset'] = data.tell()
                    data.write(binary)
                    meta.write(json.dumps(row, separators=(',',':')) + '\n')
                    counts[source]['verified'] += 1
                seen += 1
            if seen % 8192 == 0:
                print(seen, 'processed', sum(c['verified'] for c in counts.values()), 'verified', round(time.perf_counter()-start), 's', flush=True)
    report = {'arguments': vars(args), 'counts': counts, 'seconds': time.perf_counter()-start,
              'source': digest(CORPUS), 'index': digest(WORK/'index.jsonl'), 'binary': digest(WORK/'graphs.bin'),
              'parquet': {name: digest(PARQUET / f'{name}_train.parquet') for name in ('pmechdb_elem','mech_uspto_31k')}}
    for c in counts.values():
        if c.total() != 2*c['input']:
            raise ValueError('Unaccounted rows')
    (WORK/'packed.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(dict(counts))


if __name__ == '__main__':
    main()
