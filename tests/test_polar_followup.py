"""Conditional STOP, first-action supervision, and strict audit equivalence."""
from collections import Counter
from dataclasses import asdict
from types import SimpleNamespace

import pytest
torch = pytest.importorskip('torch')
from scripts import eval_polar_steps as ev
from scripts.eval_polar_followup import position, stop_diagnostic
from scripts.train_polar_followup import first_loss, first_batches, state_features, stop_loss
from scripts.compare_polar_followup import coverage, alternating_reference, stop_counts
from orgchem_mech.chem import mechanism_chain_validator as gate
from orgchem_mech.chem import macro_conservation_audit as macro
from orgchem_mech.chem.polar_step_model import PolarStepNet, ConditionalStop


def trajectories():
    return [{'states':['CBr.[OH-]', '[Br-].[CH3+].[OH-]', 'CO.[Br-]'],
             'steps':[dict(b=[[0,1,-1]], q=[[0,1],[1,-1]], pairs=[[0,1]]), None]},
            {'states':['Cl.N','[Cl-].[NH4+]'],
             'steps':[dict(b=[[0,2,-1],[1,2,1]], q=[[0,-1],[1,1]], pairs=[[1,2],[2,0]])]}]


def test_first_loss_uses_no_stop_or_second_step():
    model = PolarStepNet()
    batch, = first_batches(trajectories(), 'cpu')
    loss, size = first_loss(model, batch)
    loss.backward()
    assert size == 2 and sorted(batch[3].tolist()) == [0,1]
    assert all(p.grad is None for p in model.stop.parameters())
    assert model.flow.weight.grad.abs().sum() > 0


def test_stop_training_uses_local_initial_graph_and_masks_roots():
    model = PolarStepNet().eval()
    stop = ConditionalStop()
    rows = trajectories()
    (h,y), = state_features(rows, [model], 'cpu')
    assert y.tolist() == [0,1,1] and not h.requires_grad
    assert torch.equal(h[0,0], h[1,0]) and not torch.equal(h[1,0], h[2,0])
    loss, size = stop_loss(stop, (h,y))
    loss.backward()
    assert size == 3 and all(p.grad is None for p in model.parameters())
    assert all(p.grad is not None for p in stop.parameters())
    expected = [v for row in rows for v in stop_diagnostic(model,stop,row['states'])['S']]
    assert stop(h[:,0],h[:,1]).sigmoid().tolist() == pytest.approx(expected,abs=1e-5)


def test_stop_does_not_depend_on_future_states():
    policy, stop = PolarStepNet().eval(), ConditionalStop().eval()
    states = trajectories()[0]['states']
    full = stop_diagnostic(policy,stop,states)
    partial = stop_diagnostic(policy,stop,states[:2])
    for arm in full:
        assert full[arm][0] == pytest.approx(partial[arm][0],abs=1e-5)


def candidate(product):
    return SimpleNamespace(reactant_smiles='CBr.[OH-]', pathway_id='polar_edit_proposal',
                           major_product_smiles='CO', is_macro_only=True,
                           steps_raw=[('', '', 'CBr.[OH-]>>'+product, '')])


@pytest.mark.parametrize('product,passed', [('CO.[Br-]',True), ('CBr.[OH-]',False)])
def test_fast_audit_preserves_all_hard_fields_and_macro_flags(product, passed, monkeypatch):
    full = asdict(gate.audit_predicted_pathway(candidate(product), raise_on_macro_error=True))
    def fail(*args, **kwargs):
        pytest.fail('Unexpected soft score')
    monkeypatch.setattr(gate, 'score_pathway_mechanism_plausibility', fail)
    fast = asdict(gate.audit_predicted_pathway(candidate(product), raise_on_macro_error=True,
                                              compute_plausibility=False))
    assert fast['passed_strict_gate'] == passed
    assert fast['mech_plausibility_breakdown'] == {'computed':0.}
    for key in ('mech_plausibility_score','mech_plausibility_breakdown'):
        full.pop(key)
        fast.pop(key)
    assert full == fast


def test_fast_audit_propagates_macro_audit_failure(monkeypatch):
    def unavailable(*args, **kwargs):
        raise RuntimeError('unavailable')
    monkeypatch.setattr(macro, 'audit_macro_conservation', unavailable)
    with pytest.raises(RuntimeError, match='unavailable'):
        gate.audit_predicted_pathway(candidate('CO.[Br-]'), raise_on_macro_error=True,
                                     compute_plausibility=False)


@pytest.mark.parametrize('prob,expansions', [(.9,1),(.1,2)])
def test_top_one_requires_prefix_bound(monkeypatch, prob, expansions):
    def action(s):
        return SimpleNamespace(product=s,score=1.)
    monkeypatch.setattr(ev,'one_step',lambda *a,**kw:[action('CCO')])
    monkeypatch.setattr(ev,'predict',lambda model,g:(g.smiles,None))
    def decode(g,scores,**kwargs):
        return [action('CO')] if scores=='CCO' else []
    monkeypatch.setattr(ev,'decode',decode)
    monkeypatch.setattr(ev,'stop_scores',lambda m,graphs:[prob if g.smiles=='CCO' else .95 for g in graphs])
    *_, full = ev.recursive(None,'CC',Counter())
    *_, fast = ev.recursive(None,'CC',Counter(),fast=True,top_one=True)
    assert fast[-1][1] == full[-1][1][:1] and len(fast)==expansions


def test_coverage_distinguishes_absent_and_low_ranked_candidates():
    assert position(['a','b'],'b')==2 and position(['a','b'],'c')==0
    rows=[dict(source=1,all_sources=2,sinks=[2,3],edges=edges,raw_edit=edit,state=rank,available=13)
          for edges,edit,rank in [([3,4],9,2),([3,10],0,0),([1,4],0,0),([1,4],35,12)]]
    summary=coverage(rows)
    assert summary['arrows']==8 and summary['at'][4]['sinks']==8
    assert summary['at'][8]['state']==1 and summary['at'][16]['state']==2
    assert summary['stages']==dict(in_beam=1,missing_edge=1,missing_action=1,after_action=1)


def test_endpoint_verification_deduplicates_across_arms_and_seeds(monkeypatch):
    from scripts.compare_polar_steps import verify_endpoints
    from orgchem_mech.chem import polar_edit_unfold
    seen = []
    def unfold(lhs, proposal, **kwargs):
        assert proposal.is_macro_only and kwargs['budget_ms']==110
        seen.append((lhs, proposal.product))
        return SimpleNamespace(steps_raw=[1,2])
    monkeypatch.setattr(polar_edit_unfold,'unfold_polar_proposal',unfold)
    rows=[dict(id=1, seed=seed, metrics=dict(F=dict(products=['CO.[Br-]'],rank=1),
                                          S=dict(products=['CO.[Br-]'],rank=1), T={}))
          for seed in ev.P['seeds']]
    summary=verify_endpoints(rows,{1:'CBr.[OH-]'},110,methods='FS')
    assert seen==[('CBr.[OH-]','CO.[Br-]')]
    assert summary['by_seed'][42]['S']['correct_multi']==1
    assert summary['by_seed'][7]['F']['correct_verified']==1


def test_representability_and_stop_counts():
    assert all(alternating_reference(r['steps'][0]) for r in trajectories())
    ring = [[0,1,1],[1,2,-1],[2,3,1],[0,3,-1]]
    assert alternating_reference(dict(b=ring,q=[]))
    assert not alternating_reference(dict(b=ring+[[4,5,1]],q=[[4,1],[5,-1]]))
    assert not alternating_reference(dict(b=[[0,1,1],[1,2,1]],q=[[0,1],[2,-1]]))
    assert stop_counts([[.5],[.4,.6,.1]]) == dict(tp=1,fp=1,fn=1,tn=1,single_tp=1)
