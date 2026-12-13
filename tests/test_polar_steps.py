"""Local fixtures for trajectory projection, termination and leak-free autoregression."""
from collections import Counter
from types import SimpleNamespace

import pytest
import numpy as np

torch=pytest.importorskip('torch')
from scripts.polar_trajectory_data import verify, InvalidTrace
from scripts.split_polar_steps import group_of, key
from scripts.train_polar_steps import pack, loss_for, examples
from scripts import eval_polar_steps as ev
from scripts.compare_polar_steps import cluster_ci, calibration, decision
from orgchem_mech.chem.polar_step_model import grouped_log_softmax, PolarStepNet
from orgchem_mech.chem.polar_edit_model import make_graph, pack_graphs


def records():
    return [dict(split='train',rxn_idx=4,step_idx_forward=i,step_idx_retro=1-i,rxn_length=2,
                 mech_smi_equ=code,elem_reac_equ=left,elem_prod_equ=right,rxn_prod_equ='CO.[Br-]')
            for i,(left,right,code) in enumerate([
               ('[OH-].CBr','[CH3+].[Br-].[OH-]','[OH-].[CH3:5][Br:7]|((5,7),7)'),
               ('[Br-].[CH3+].[OH-]','CO.[Br-]','[Br-].[CH3+:7].[OH-:3]|(3,7)')])]


def test_replay_keeps_spectators_and_recovers_net_with_reused_maps():
    row=verify(records())
    assert len(row['steps'])==2 and len(row['net']['b'])==2
    assert len(list(examples([row],'A')))==1
    sequence=list(examples([row],'BC'))
    assert [x is None for _,x in sequence]==[False,False,True]
    assert row['states'][-1]=='CO.[Br-]'
    assert row==verify(records()[::-1])


@pytest.mark.parametrize('field,value,reason',[
    ('step_idx_forward',5,'incomplete'),('rxn_length',3,'incomplete'),('split','val','source_or_split'),
    ('rxn_prod_equ','CO','terminal_mismatch'),('elem_prod_equ','CO','step_replay')])
def test_bad_history_is_not_a_stop_label(field,value,reason):
    rows=records()
    rows[-1][field]=value
    with pytest.raises(InvalidTrace,match=reason):
        verify(rows)


def test_concerted_electron_flow_stays_together():
    row=dict(split='train',rxn_idx=2,step_idx_forward=0,step_idx_retro=0,rxn_length=1,
             mech_smi_equ='[NH3:1].[H:2][Cl:3]|(1,2);((2,3),3)',elem_reac_equ='N.Cl',
             elem_prod_equ='[NH4+].[Cl-]',rxn_prod_equ='[NH4+].[Cl-]')
    trace=verify([row])
    assert len(trace['steps'])==1 and len(trace['steps'][0]['pairs'])==2
    assert len(trace['net']['b'])==2


def test_directional_sink_indices_and_masked_stop():
    trace=verify(records())
    batch=pack(list(examples([trace],'BC')),'cpu')
    graph,yb,yq,length,donor,ptr,weight=batch
    u,v=graph[2:4]
    assert torch.equal(torch.cat([u,v])[ptr],donor)
    assert torch.all(graph[6][donor]==torch.tensor([0,1]))
    assert torch.all(yq[graph[6]==2]==-100) and torch.all(yb[graph[6][u]==2]==-100)
    assert length.tolist()==[0,0,-100] and weight.tolist()==[1,1]
    model=PolarStepNet()
    loss=loss_for(model,batch)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_terminal_only_supervises_stop_and_encoder():
    model=PolarStepNet()
    loss=loss_for(model,pack([('CO',None)],'cpu'))
    loss.backward()
    assert loss.isfinite() and model.stop[-1].bias.grad.abs().sum()>0
    assert model.pair[-1].bias.grad.abs().sum()==0


def test_group_softmax_never_normalizes_across_graphs():
    x=torch.tensor([10.,100.,10.,100.,100.],requires_grad=True)
    groups=torch.tensor([0,1,0,1,1])
    logp=grouped_log_softmax(x,groups,2)
    assert torch.allclose(logp.exp(),torch.tensor([.5,1/3,.5,1/3,1/3]))
    logp.sum().backward()
    assert x.grad.isfinite().all()


def test_stop_head_batch_invariance():
    policy=PolarStepNet().eval()
    graphs=[make_graph('CO'),make_graph('CCO')]
    grouped=ev.stop_scores(policy,graphs)
    single=[ev.predict(policy,g)[1][3][0].sigmoid().item() for g in graphs]
    assert grouped==pytest.approx(single,abs=1e-5)


def test_holdout_requires_each_axis_to_be_absent():
    row={'scaffold':'s','signature':'x'}
    assert group_of(row,set(),set())=='both'
    assert group_of(row,{'s'},set())=='signature_only'
    assert group_of(row,set(),{'x'})=='scaffold_only'
    assert group_of(row,{'s'},{'x'})=='seen'
    assert key('N.C.C')==key('C.N')


def test_recursive_expands_predicted_state_and_rejects_cycles(monkeypatch):
    def proposal(s):
        return SimpleNamespace(product=s,score=1.)
    visited=[]
    monkeypatch.setattr(ev,'one_step',lambda *a:[proposal('CCO')])
    monkeypatch.setattr(ev,'predict',lambda model,g:(g.smiles,None))
    def fake_decode(g,scores,**kwargs):
        visited.append(scores)
        return [proposal('C'),proposal('CCO')]
    monkeypatch.setattr(ev,'decode',fake_decode)
    monkeypatch.setattr(ev,'stop_scores',lambda m,graphs:[.5]*len(graphs))
    counts=Counter()
    _,_,snapshots=ev.recursive(None,'C',counts)
    assert visited==['CCO'] and counts['cycle']==2
    assert snapshots[-1][1][0][0]==('CCO',)


def test_ranking_deduplicates_and_reports_missing_predictions():
    records=ev.ranked([(('a','c'),-3.),(('c',),-1.),(('b',),-2.)])
    assert len(records)==2 and records[0][0]==('c',)
    r=ev.result([],3.5,['a','b'])
    assert r['rank']==0 and r['conf'] is None and not r['exact_path']
    assert calibration([r])==dict(ece=None,brier=None)


def test_cluster_bootstrap_uses_each_trajectory_once():
    rows=[dict(id=i,seed=seed,scaffold=str(i),signature=str(i%2),metrics={'A':{'rank':0},'C':{'rank':1}})
          for seed in ev.P['seeds'] for i in range(6)]
    ci=cluster_ci(rows)
    assert ci['n']==6 and ci['interval_pp']==[100.,100.]
    with pytest.raises(ValueError,match='unpaired'):
        cluster_ci(rows[:-1])


def test_slow_model_cannot_pass_with_accuracy_only():
    metrics=dict(A=dict(ece=.1,brier=.1,p95_ms=1.),C=dict(ece=.1,brier=.1,p95_ms=3.),C_vs_A=dict(delta_pp=9))
    status=decision({s:metrics for s in ev.P['seeds']},dict(delta_pp=9,interval_pp=[2,15]))
    assert not status['pass'] and not status['criteria']['cost']
