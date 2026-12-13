"""Isolation, arrow conversion and compact training-batch invariants."""
from collections import Counter
import json
import numpy as np
import pytest

pytest.importorskip('sklearn')
torch = pytest.importorskip('torch')
from scripts.audit_split_isolation import _isolate_polar_pool
from scripts.build_polar_scale import arrow_labels, encode, process, signature
from scripts.split_polar_scale import filter_auxiliary, key
from scripts.train_polar_scale import batches, pack, unpack, feature_lut, signature_weights, supervised_loss
from scripts.eval_polar_scale import groups
from scripts.compare_polar_scale import compare_runs
from orgchem_mech.chem.polar_edit_graph import make_graph, materialize
from orgchem_mech.chem.polar_edit_model import pack_graphs, PolarEditNet, SCHEMA, load_policy


def test_ordered_arrow_and_formal_charge():
    bonds,charge = arrow_labels('(1, 2);((2, 3), 3)')
    assert bonds == {(1,2):1,(2,3):-1} and charge == Counter({1:1,3:-1})
    bonds,charge = arrow_labels('((1,2),3);((3,4),4)')
    assert bonds == {(1,2):-1,(2,3):1,(3,4):-1} and charge == Counter({1:1,4:-1})
    with pytest.raises((ValueError,SyntaxError)):
        arrow_labels("__import__('os')")


def test_arrow_and_mapping_agree_and_wrong_target_fails():
    base = ('test','test')
    left = '[Cl-:1].[CH3:2][Br:3]'
    target = 'CCl.[Br-]'
    arrow = left+'|(1,2);((2,3),3)'
    mapped = left+'>>[CH3:2][Cl:1].[Br-:3]'
    assert process((*base,arrow,target,[])) == process((*base,mapped,None,[]))
    assert process((*base,arrow,'CCl',[])) == 'replay_mismatch'
    assert process((*base,left+'|(1,4)',target,[])) == 'unmapped_arrow'


def test_compact_batch_preserves_distance_edges_and_hydrogen_transfer():
    rows=[]
    graphs=[]
    buf=bytearray()
    for raw, product in [('[NH3+:2][H:4].[O-:1][CH3:3]|(1,4);((4,2),2)','CO.N'),
                         ('CCCCCC[CH2:2][Br:3].[Cl-:1]|(1,2);((2,3),3)','CCCCCCCCl.[Br-]')]:
        row, binary = process(('test','t',raw,product,[]))
        row['offset'] = len(buf)
        buf.extend(binary)
        rows.append(row)
        graphs.append(make_graph(row['reactant_smiles']))
    cached, bonds, charges, size = unpack(pack(rows,[np.frombuffer(buf,dtype=np.uint8)],'cpu'),feature_lut('cpu'))
    plain = pack_graphs(graphs,'cpu')
    assert all(torch.equal(a,b) for a,b in zip(cached[:-1],plain[:-1]))
    assert cached[-1] == plain[-1] == 2
    assert (bonds==1).sum() == (bonds==2).sum() == 2
    assert (charges==1).sum() == (charges==2).sum() == 2
    assert size.tolist()==[1,1]
    assert signature(graphs[0],[(0,1,-1)]) == signature(graphs[0],[(1,0,-1)])


def test_decontamination_removes_full_trajectories_and_conflicting_answers():
    def row(lhs,product,trajectory,scaffold='s',sig='e'):
        return dict(reactant_smiles=lhs,product=product,trajectory=[trajectory],scaffold=scaffold,signature=sig)
    rows=[row('C.N','P',1),row('CC','S',1),row('CCO','P',2,'test'),row('CN','O',3,sig='held'),
          row('CCN','C',4),row('CCN','N',5),row('CO','O',6),row('CO','O',7)]
    kept,counts=filter_auxiliary(rows,{key('N.C.C')},{'test'},{'held'})
    assert kept==[rows[6]]
    assert counts=={'duplicate':1,'scaffold':1,'state_or_trajectory':2,'edit_signature':1,'conflicting_products':2}


def test_audit_filters_entire_known_trajectory_and_exposes_only_counts(tmp_path):
    rows=[dict(id=str(i),reactant_smiles=s,trajectory=[i//2]) for i,s in enumerate(['CC','CCC','CCN','CCO','CO','C'])]
    (tmp_path/'candidates.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    stats=_isolate_polar_pool(tmp_path,{'CC'},{'3'})
    assert stats==dict(candidate_rows=6,blocked_rows=2,related_rows=2,kept=2)
    assert [json.loads(s)['id'] for s in (tmp_path/'train.jsonl').read_text().splitlines()]==['4','5']


def test_batch_budget_and_nesting_are_exact():
    rows=[dict(id=i,n=2+i%13) for i in range(101)]
    result=list(batches(rows,8,120,42))
    assert sorted(r['id'] for group in result for r in group)==list(range(101))
    assert all(len(g)<=8 and sum(x['n']*(x['n']-1)//2 for x in g)<=120 for g in result)
    assert rows[0]==dict(id=0,n=2) and result==list(batches(rows,8,120,42))


def test_balancing_applies_same_graph_weight_to_all_heads():
    rows=[{'signature':k} for k in 'aaaab']
    w=signature_weights(rows)
    assert w['b']==pytest.approx(2*w['a'])
    assert 4*w['a']+w['b']==pytest.approx(5)
    inputs=pack_graphs([make_graph('C'),make_graph('CC')],'cpu')
    lengths=[len(inputs[2]),len(inputs[6]),2]
    logits=[torch.zeros(n,3) for n in lengths]
    targets=[torch.ones(n,dtype=torch.long) for n in lengths]
    original=supervised_loss(logits,targets,inputs)
    assert torch.allclose(original,supervised_loss(logits,targets,inputs,torch.ones(2)))
    assert supervised_loss(logits,targets,inputs,torch.tensor([1.,0.])).item()==pytest.approx(2*np.log(3))


def test_double_holdout_and_paired_id_guard():
    held=[dict(id=str(i),family=i<3,scaffold=i>0,labelled=i!=1) for i in range(4)]
    assert groups(held)['both']==[1,2] and groups(held)['both_labelled']==[2]
    with pytest.raises(ValueError,match='Non-paired'):
        compare_runs({'a':{'rows':held[::-1]}},{'holdout':held})


@pytest.mark.parametrize('width',[192,384])
def test_scaled_policy_loads_without_changing_defaults(tmp_path,width):
    model=PolarEditNet(hidden=width)
    torch.save({'schema':SCHEMA,'weights':model.state_dict(),'config':model.config},tmp_path/'w.pt')
    assert load_policy(tmp_path/'w.pt').config['hidden']==width
    assert PolarEditNet().config['hidden']==64
