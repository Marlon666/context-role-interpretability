from core import *

def main():
    data,meta=prepare();checks=[]
    a={r['group'] for r in meta['discovery']};b={r['group'] for r in meta['confirmation']}
    assert not a&b;checks.append('Discovery and confirmation source groups are disjoint.')
    for split,d in data.items():
        assert torch.equal(d['A']['input_ids'][d['A']['response_mask']],d['B']['input_ids'][d['B']['response_mask']])
        changed=d['original']['input_ids']!=d['response']['input_ids']
        assert not (changed&~d['original']['response_mask']).any()
        ix=np.flatnonzero(d['eligible'])
        for rm in d['random_masks'].values():
            assert torch.equal(rm[ix].sum(1),d['evidence_mask'][ix].sum(1))
            assert not (rm[ix]&d['evidence_mask'][ix]).any()
    checks.append('Context swaps preserve exact response tokens; response masking changes response positions only.')
    checks.append('All rationale controls match token count and exclude evidence positions.')
    errors={}
    for seed in CFG['seeds']:
        r=json.loads((ROOT/f'results/confirmation_{seed}.json').read_text());z=np.load(ROOT/f'results/pair_effects_{seed}.npz')
        selected=json.loads((ROOT/f'results/discovery_{seed}.json').read_text())
        assert sum(len(x) for x in selected['heads']['selection'].values())==6
        assert sum(len(x) for x in selected['units']['selection'].values())==20
        for name in ['D1','D2','D3']:
            ix=z['D3_indices'] if name=='D3' else slice(None)
            delta=z['delta'][ix].astype(np.float64)
            ef=z[f'{name}_forward'].astype(np.float64);er=z[f'{name}_reverse'].astype(np.float64)
            F=1-(((delta-ef)**2+(delta-er)**2)/2).sum()/(delta**2).sum()
            err=abs(F-r['directions'][name]['F']);assert err<1e-6;errors[f'{seed}_{name}']=err
        for kind in ['heads','units']:
            counts={k:len(v) for k,v in selected[kind]['selection'].items()}
            for s in selected[kind]['random_sets']:
                assert {k:len(v) for k,v in s.items()}==counts
                assert all(len(set(v))==len(v) for v in s.values())
    checks.append('All nine primary recovery scores recompute from raw bidirectional effects in float64 within 1e-6.')
    checks.append('Selected/random heads and units have matched per-layer counts and no within-set duplicates.')
    impl=json.loads((ROOT/'results/implementation_checks.json').read_text())
    assert max(v for rec in impl.values() for v in rec.values())<1e-5
    checks.append('Seven intervention implementation checks pass in each of three seeds.')
    rec=json.loads((ROOT/'results/start.json').read_text());assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==rec['protocol_sha256']
    checks.append('Protocol hash remains identical to its pre-result record.')
    # Independently replay an exact head intervention from saved component indices.
    model=model_at(BASE/'checkpoints/response_context_17',17);d=data['confirmation']
    A=subset_enc(d['A'],slice(0,16));B=subset_enc(d['B'],slice(0,16));ca=capture(model,A);cb=capture(model,B)
    selection=json.loads((ROOT/'results/discovery_17.json').read_text())['heads']['selection']
    ef,er=pair_patch(model,A,B,ca,cb,'heads',selection)
    z=np.load(ROOT/'results/pair_effects_17.npz')
    err=max(float(np.max(np.abs(ef-z['D1_forward'][:16]))),float(np.max(np.abs(er-z['D1_reverse'][:16]))))
    assert err<1e-5;checks.append('Reloaded checkpoint reproduces saved forward and reverse head patches on 16 cases.')
    save_json(ROOT/'results/verification.json',dict(status='PASS',checks=checks,score_recompute_max_error=max(errors.values()),
              checkpoint_replay_max_error=err,protocol_sha256=rec['protocol_sha256'],timestamp=time.time()))
    log('verification_complete',status='PASS',checks=len(checks))

if __name__=='__main__':main()
