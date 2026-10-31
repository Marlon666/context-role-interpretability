"""Reference checks for the implemented PIT loss and sentence-constrained decoder."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import training_runner as sut

def main():
    rng=np.random.default_rng(20261031)
    for _ in range(50):
        n=18;z=rng.integers(-4,5,size=(n,4)).astype(float)
        sw=np.full(n,-1);ew=sw.copy();sent=np.full(n,-1)
        for j in range(2,n):sw[j]=ew[j]=j-2;sent[j]=(j-2)//5
        for slot in (0,1):
            got=sut.best_span(z,sw,ew,slot,sent)
            expected=min((-(z[s,2*slot]+z[e,2*slot+1]),int(sw[s]),int(ew[e]),s,e)
                         for s in range(2,n) for e in range(s,n) if sent[s]==sent[e])
            assert (got['start_word'],got['end_word'],got['start_token'],got['end_token'])==expected[1:]
    max_error=0.
    for _ in range(50):
        z=rng.normal(size=(5,9,4)).astype(np.float32)
        mask=np.zeros((5,9),dtype=np.uint8);mask[:,[0,2,4,7]]=1
        target=rng.choice([0,2,4,7],size=(5,2,2)).astype(np.int64)
        got=float(sut.matching_loss(torch.from_numpy(z),torch.from_numpy(mask),torch.from_numpy(mask),torch.from_numpy(target)))
        expected=[]
        for b in range(5):
            costs=np.zeros((2,2))
            for slot in (0,1):
                for endpoint in (0,1):
                    logits=z[b,:,2*slot+endpoint].astype(float);logits[mask[b]==0]=-1e9
                    m=max(logits);logden=m+np.log(np.exp(logits-m).sum())
                    for dst in (0,1):costs[slot,dst]+=logden-logits[target[b,dst,endpoint]]
            expected.append(min(costs[0,0]+costs[1,1],costs[0,1]+costs[1,0])/4)
        max_error=max(max_error,abs(got-float(np.mean(expected))))
        assert np.isclose(got,np.mean(expected),atol=1e-6)
    result={'status':'PASS','decoder_reference_cases':100,'pit_loss_reference_batches':50,
            'maximum_loss_absolute_error':max_error,'gpu_used':False,'pretrained_loaded':False,
            'runner_sha256':hashlib.sha256((ROOT/'training_runner.py').read_bytes()).hexdigest(),
            'verifier_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results/verification_loss_decoder_independent.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
