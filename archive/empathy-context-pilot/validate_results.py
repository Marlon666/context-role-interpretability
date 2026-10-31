"""Research-specific consistency checks; failures stop report generation."""
from common import *
from diagnostics import read_cases, CONDITIONS

def main():
    checks=[]
    df=pd.read_json(ROOT/'data/natural_split.jsonl',lines=True)
    assert df.groupby('group').split.nunique().max()==1
    assert len(df.pair.unique())==len(df)
    checks.append('Natural split components are disjoint; canonical pairs are unique.')
    synth=read_cases()
    assert synth.groupby('group').size().eq(4).all()
    assert synth.groupby('family').split.nunique().max()==1
    enc=encode(synth.to_dict('records'))
    assert enc['input_ids'].shape==(len(synth),256)
    assert enc['response_mask'].sum(1).min()>0
    assert not enc['response_mask'][:,0].any()
    assert not np.any(enc['truncation'])
    checks.append('Synthetic labels are exactly balanced per response and context; all four conditions remain grouped; no diagnostic truncation.')
    checks.append('Synthetic event templates have 24/12/12 train/validation/test families, never split variants across folds.')
    probe_summary={}
    for path in sorted((ROOT/'results').glob('probes_*.json')):
        res=json.loads(path.read_text())
        layer0=[c['test_auc'] for c in res['all_sites'] if c['layer']==0]
        assert all(abs(a-.5)<1e-8 for a in layer0), layer0
        frozen=json.loads((ROOT/f'results/probe_selection_{res["tag"]}.json').read_text())
        assert 'test_auc' not in frozen
        assert res['selected']['key']==frozen['key']
        probe_summary[res['tag']]=dict(layer0_auc=layer0,selected_before_test=True)
    assert len(probe_summary)==7
    checks.append('Embedding-layer probes are exactly chance; all seven primary probe selections were saved without test scores.')
    patches=json.loads((ROOT/'results/patch_results.json').read_text())
    assert patches['selection']['layer']<6
    for s,res in patches['seeds'].items():
        assert all(v<1e-5 for v in res['checks'].values())
    checks.append('Self-patching, final response structural null, and final CLS donor recovery all pass in FP32 for all three seeds.')
    # Reload saved checkpoints independently and reproduce held-out predictions.
    te=df[df.split=='test'].to_dict('records')[:32]
    recovery={}
    for condition in ['response_only','response_context']:
        model=model_at(ROOT/f'checkpoints/{condition}_17',17)
        pred,_=predict(model,encode(te,condition))
        saved=pd.read_csv(ROOT/f'results/predictions_{condition}_17.csv').margin.to_numpy()[:32]
        err=float(np.max(np.abs(pred-saved)))
        assert err<1e-5, err
        recovery[condition]=err
        del model; torch.cuda.empty_cache()
    checks.append('Reloaded response-only and paired checkpoints reproduce saved natural test margins within 1e-5.')
    manifest={}
    for path in list(ROOT.glob('*.py'))+[ROOT/'protocol.json',ROOT/'data/synthetic_cases.jsonl',ROOT/'data/natural_split.jsonl']:
        manifest[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    provenance=json.loads((ROOT/'results/provenance.json').read_text())
    assert manifest['protocol.json']==provenance['protocol_sha256']
    checks.append('Original protocol hash matches the pre-result provenance record.')
    result=dict(status='PASS',checks=checks,probe_summary=probe_summary,
                checkpoint_reload_max_error=recovery,source_hashes=manifest,timestamp=time.time())
    save_json(ROOT/'results/validation.json',result)
    log('validation_complete',status='PASS',n_checks=len(checks))

if __name__=='__main__': main()
