"""Independent CPU audit of DEV native-state patches; no production imports/forward."""
from __future__ import annotations
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib,json,math,os,traceback
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/causal_dev'
CONDS=('natural_a','natural_b','query','self','context','random_103','random_211','random_307','random_401')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

class Audit:
    def __init__(self):self.checks=0;self.failed=0;self.failures=[];self.hashes={};self.derived={}
    def check(self,value,name,detail=None):
        self.checks+=1
        if not bool(value):
            self.failed+=1
            if len(self.failures)<200:self.failures.append(dict(name=name,detail=detail))
    def equal(self,x,y,name):self.check(x==y,name,dict(actual=x,expected=y) if x!=y else None)
    def near(self,x,y,name,atol=1e-10):self.check(math.isfinite(float(x)) and math.isfinite(float(y)) and math.isclose(float(x),float(y),rel_tol=1e-8,abs_tol=atol),name,dict(actual=x,expected=y))
    def array(self,x,y,name,atol=1e-10,rtol=1e-8):
        x,y=np.asarray(x),np.asarray(y);self.equal(x.shape,y.shape,name+'/shape')
        if x.shape==y.shape:self.check(np.isfinite(x).all() and np.isfinite(y).all() and np.allclose(x,y,atol=atol,rtol=rtol),name+'/values',dict(max_abs=float(np.max(np.abs(x.astype(float)-y.astype(float)))) if x.size else 0.))
    def file(self,path,expected=None):
        p=str(Path(path).resolve());digest=sha(path);self.hashes[p]=digest
        if expected is not None:self.equal(digest,expected,'hash/'+p)
        return digest
    def read(self,path,lines=False):
        self.file(path)
        with Path(path).open(encoding='utf-8') as f:return [json.loads(s) for s in f if s.strip()] if lines else json.load(f)
    def npz(self,path):
        self.file(path)
        with np.load(path,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}

def compare(a,x,y,name):
    if isinstance(y,dict):
        a.equal(set(x),set(y),name+'/keys')
        for k in y:
            if k in x:compare(a,x[k],y[k],name+'/'+str(k))
    elif isinstance(y,(list,tuple)):
        a.equal(len(x),len(y),name+'/length')
        for i,(xx,yy) in enumerate(zip(x,y)):compare(a,xx,yy,name+'/'+str(i))
    elif isinstance(y,(float,np.floating)):a.near(x,y,name)
    else:a.equal(x,y,name)

def endpoints(arr,row,span):
    ss=np.flatnonzero(arr['start_word'][row]==span[0]);ee=np.flatnonzero(arr['end_word'][row]==span[1])
    return (int(ss[0]),int(ee[0])) if len(ss)==len(ee)==1 else None

def check_preparation(a):
    a.file(__file__);p=a.read(ROOT/'causal_protocol.json');prep=a.read(OUT/'preparation.json');execution=a.read(OUT/'execution.json');complete=a.read(OUT/'completion.json')
    for name,key in (('causal_protocol.json','protocol_sha256'),('causal_runner.py','runner_sha256'),('training_runner.py','training_runner_sha256'),('data/prepared_manifest.json','prepared_data_sha256')):a.file(ROOT/name,prep[key])
    for name,key in (('pairs.jsonl','pairs_sha256'),('excluded_pairs.jsonl','excluded_pairs_sha256')):a.file(OUT/name,prep[key])
    a.file(OUT/'preparation.json',execution['preparation_sha256']);a.file(execution['checkpoint']['path'],execution['checkpoint']['sha256'])
    a.equal(execution['conditions'],list(CONDS),'all9 conditions');a.equal(execution['layers'],list(range(7)),'all7 layers');a.equal(execution['split'],'dev','DEV only');a.equal(execution['test_inference'],False,'no TEST inference')
    a.check(prep['created_epoch']<execution['started_epoch']<complete['completed_epoch'],'chronology');a.equal(complete['model_state_before'],complete['model_state_after'],'recorded parameter invariance');a.equal(complete['model_state_before'],execution['checkpoint']['state_hash'],'selected model identity')
    ordinary=a.read(ROOT/'results/summary.json')['selected']['full'];a.equal(ordinary['checkpoint'],execution['checkpoint'],'same original DEV selected checkpoint');a.equal(ordinary['threshold'],execution['threshold'],'same fixed DEV threshold')
    baseprep=a.read(ROOT/'data/prepared_manifest.json')
    for path,digest in baseprep['output_hashes'].items():
        if '_dev.' in path:a.file(path,digest)
    arr=a.npz(ROOT/'data/encoded_dev.npz');qs=a.read(ROOT/'data/queries_dev.jsonl',True);rs=a.read(ROOT/'data/rows_dev.jsonl',True);events={v['doc_key']:v for v in a.read(ROOT/'data/events_dev.jsonl',True)}
    pairs=a.read(OUT/'pairs.jsonl',True);excluded=a.read(OUT/'excluded_pairs.jsonl',True);rolefield=baseprep['configuration']['query_field_positions']['role'];bydoc=defaultdict(list)
    for qi,q in enumerate(qs):
        if len(q['gold_spans'])==1:bydoc[q['doc_key']].append(qi)
    expected={};reject={};count=0
    for doc,items in bydoc.items():
        for ai in items:
            for bi in items:
                if ai==bi:continue
                qa,qb=qs[ai],qs[bi];ga,gb=qa['gold_spans'][0],qb['gold_spans'][0]
                if max(ga[0],gb[0])<=min(ga[1],gb[1]):continue
                count+=1;key=(qa['id'],qb['id'])
                if qa['capacity']!=qb['capacity']:reject[key]='different_capacity';continue
                aa={rs[i]['window_index']:i for i in qa['window_rows']};bb={rs[i]['window_index']:i for i in qb['window_rows']};chosen=[]
                for wi in sorted(aa.keys()&bb.keys()):
                    row=aa[wi];ta=endpoints(arr,row,ga);tb=endpoints(arr,row,gb)
                    if ta is not None and tb is not None:chosen=[wi,row,bb[wi],ta,tb];break
                if not chosen:reject[key]='no_common_full_gold_window';continue
                wi,ra,rb,ta,tb=chosen
                if not np.array_equal(arr['input_mask'][ra],arr['input_mask'][rb]):reject[key]='different_role_length_or_mask';continue
                pos=[i for i in rolefield if arr['input_mask'][ra,i]];forbidden=set(range(ta[0],ta[1]+1))|set(range(tb[0],tb[1]+1));trigger=events[doc]['trigger']
                for word in range(trigger[0],trigger[1]+1):
                    tt=endpoints(arr,ra,[word,word])
                    if tt:forbidden.update(range(tt[0],tt[1]+1))
                control=[i for i in range(64,512) if arr['word_sentence'][ra,i]>=0 and i not in forbidden]
                def rank(i):
                    text='|'.join(map(str,(doc,wi,min(ai,bi),max(ai,bi),'control',i)));return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'little'),i
                control.sort(key=rank)
                if len(control)<len(pos):reject[key]='insufficient_control_tokens';continue
                expected[key]=dict(query_a=ai,query_b=bi,row_a=ra,row_b=rb,window_index=wi,role_positions=pos,control_positions=sorted(control[:len(pos)]),tokens_a=list(ta),tokens_b=list(tb),gold_a=ga,gold_b=gb)
    a.equal(len(pairs),len(expected),'all eligible pairs included');a.equal(count,prep['coverage']['original_directed_nonoverlap_single_gold_pairs'],'all initial candidate pairs');a.equal({(x['query_a'],x['query_b']):x['reason'] for x in excluded},reject,'all exclusions exact')
    observed=set()
    for pair in pairs:
        key=(qs[pair['query_a']]['id'],qs[pair['query_b']]['id']);observed.add(key);exp=expected[key]
        for name,value in exp.items():a.equal(pair[name],value,pair['id']+'/'+name)
        a.equal(pair['source_url'],qs[pair['query_a']]['source_url'],'source URL alignment');a.equal(pair['capacity'],qs[pair['query_a']]['capacity'],'capacity');a.equal(pair['capacity'],1,'actual mechanism population capacity1')
        a.equal(pair['event_type'],qs[pair['query_a']]['event_type'],'event type alignment')
        ra,rb=pair['row_a'],pair['row_b'];outside=np.ones(512,bool);outside[pair['role_positions']]=False
        a.array(arr['input_ids'][ra][outside],arr['input_ids'][rb][outside],'identical input outside complete active role field',0,0)
        for name in ('input_mask','start_word','end_word','word_sentence','start_valid','end_valid'):a.array(arr[name][ra],arr[name][rb],'pair '+name+' exact',0,0)
        reverse=expected[(key[1],key[0])];a.equal(pair['control_positions'],reverse['control_positions'],'both directions same control sites')
    a.equal(observed,set(expected),'eligible identity set exact');a.equal(len(set(v['id'] for v in pairs)),len(pairs),'unique pair ids');a.equal(len(pairs),complete['pairs'],'completed all pairs')
    a.derived['coverage']=dict(pairs=len(pairs),events=len({x['doc_key'] for x in pairs}),source_urls=len({x['source_url'] for x in pairs}),exclusions=dict(Counter(reject.values())))
    return p,prep,execution,complete,arr,pairs

def all_candidates(arr,row):
    ss=np.flatnonzero(arr['start_word'][row]>=0);ee=np.flatnonzero(arr['end_word'][row]>=0);s,e=np.meshgrid(ss,ee,indexing='ij');valid=(s<=e)&(arr['word_sentence'][row,s]==arr['word_sentence'][row,e]);s,e=s[valid],e[valid]
    # Starts/ends are in original-word order. Flat argmax therefore implements
    # earliest start/end ties while enumerating EVERY valid pair (no prefix-max).
    return s,e,arr['start_word'][row,s],arr['end_word'][row,e]

def decode_brute(z,candidates,threshold,capacity):
    s,e,ws,we=candidates;z=np.asarray(z,dtype=float);n=len(z)
    score=z[:,s,0::2]+z[:,e,1::2];choice=np.argmax(score,axis=1);rr=np.arange(n)[:,None];kk=np.arange(2)[None,:]
    best=score[rr,choice,kk]-(z[:,0,0::2]+z[:,0,1::2]);starts=ws[choice];ends=we[choice]
    preds=[]
    for i in range(n):
        order=sorted(range(2),key=lambda k:(-best[i,k],int(starts[i,k]),int(ends[i,k]),k));preds.append([[int(starts[i,k]),int(ends[i,k])] for k in order if best[i,k]>threshold][:capacity])
    return preds

def span_values(z,t):
    z=np.asarray(z,dtype=float);s,e=t
    return (z[:,s,0::2]+z[:,e,1::2]-z[:,0,0::2]-z[:,0,1::2]).max(axis=1)

def raw_audit(a,execution,complete,arr,pairs):
    n=len(pairs);score_a=np.empty((n,7,9));score_b=np.empty_like(score_a);norms_all=np.empty_like(score_a);predictions=[None]*n;seen=[];cache={};maximum=0.
    fields=('donor_exact','recipient_exact','donor_inclusion','null_prediction','extra_or_wrong','donor_natural_output_match');indicators={k:np.empty((n,7,9),bool) for k in fields};both=np.empty(n,bool)
    for path in sorted((OUT/'raw').glob('batch_*.npz')):
        meta=a.read(path.with_suffix('.json'));a.file(path,meta['sha256']);f=a.npz(path);z=f['logits'];ix=f['pair_indices'];b=len(ix);seen.extend(map(int,ix))
        a.equal(z.shape,(7,9,b,512,4),'raw logit shape');a.check(np.isfinite(z).all(),'raw logits finite');a.equal(meta['ids'],[pairs[int(i)]['id'] for i in ix],'batch ID alignment')
        a.equal(f['delta_norms'].shape,(7,9,b),'delta norm shape');a.equal(f['per_token_norms'].shape,(7,9,b,8),'per-token norm shape')
        natural_a=z[0,0];natural_b=z[0,1]
        a.array(z[:,0],np.broadcast_to(natural_a,z[:,0].shape),'natural A repeated exact',0,0);a.array(z[:,1],np.broadcast_to(natural_b,z[:,1].shape),'natural B repeated exact',0,0)
        a.array(z[:,3],np.broadcast_to(natural_a,z[:,3].shape),'all self patches raw exact',0,0);a.array(f['replay'],natural_a,'identity replay raw exact',0,0);a.array(f['restores'],np.broadcast_to(natural_a,f['restores'].shape),'all restores raw exact',0,0)
        a.array(z[0,2],natural_b,'embedding full logit equivalence',0,0)
        for j,index in enumerate(ix):
            i=int(index);p=pairs[i];row=p['row_a'];valid=(arr['start_valid'][row]|arr['end_valid'][row]).astype(bool);a.array(z[6,2,j,valid],natural_a[j,valid],'final query patch answer/null exact',0,0)
            if row not in cache:cache[row]=all_candidates(arr,row)
            logits=z[:,:,j].reshape(63,512,4);pp=decode_brute(logits,cache[row],execution['threshold'],p['capacity']);predictions[i]=pp
            sa=span_values(logits,p['tokens_a']).reshape(7,9);sb=span_values(logits,p['tokens_b']).reshape(7,9);score_a[i]=sa;score_b[i]=sb;norms_all[i]=f['delta_norms'][:,:,j]
            pa,pb=pp[0],pp[1];both[i]=pa==[p['gold_a']] and pb==[p['gold_b']]
            a.equal(pp[2],pb,'embedding decoded donor');a.equal(pp[6*9+2],pa,'last query decoded recipient')
            for layer in range(7):
                a.equal(pp[layer*9+3],pa,'self decoded recipient')
                for ci in range(9):
                    pred=pp[layer*9+ci];indicators['donor_exact'][i,layer,ci]=pred==[p['gold_b']];indicators['recipient_exact'][i,layer,ci]=pred==[p['gold_a']];indicators['donor_inclusion'][i,layer,ci]=p['gold_b'] in pred;indicators['null_prediction'][i,layer,ci]=not pred;indicators['extra_or_wrong'][i,layer,ci]=bool(pred) and pred!=[p['gold_b']];indicators['donor_natural_output_match'][i,layer,ci]=pred==pb
            length=len(p['role_positions']);a.array(f['per_token_norms'][:,:,j,length:],np.zeros_like(f['per_token_norms'][:,:,j,length:]),'per-token padding zero',0,0)
        dn=f['delta_norms'];target=f['query_delta_norms'];a.check(np.isfinite(dn).all() and np.all(dn>=0),'finite nonnegative norms');a.array(np.linalg.norm(f['per_token_norms'].astype(float),axis=-1),dn,'per-token norms reconstruct global norm',2e-5,2e-5)
        a.array(dn[:,2],target,'query change norm equals saved target',2e-5,2e-5)
        for ci in (5,6,7,8):a.array(dn[:,ci],target,'random delta norm matches actual query delta',2e-5,2e-5)
        for ci in (0,1,3):a.array(dn[:,ci],np.zeros_like(target),'natural/self zero norm',0,0)
        a.array(dn[0,4],np.zeros(b),'embedding context control zero since passage identical',0,0)
        for actual,expected in ((z[:,3],np.broadcast_to(natural_a,z[:,3].shape)),(f['replay'],natural_a),(f['restores'],np.broadcast_to(natural_a,f['restores'].shape)),(z[0,2],natural_b)):maximum=max(maximum,float(np.max(np.abs(actual-expected))))
    a.equal(sorted(seen),list(range(n)),'all raw indices exactly once');a.near(complete['max_sanity_logit_error'],maximum,'independent identity max error',0.)
    a.derived['raw_sanity_max_error']=maximum;a.derived['both_correct']=dict(directed_pairs=int(both.sum()),source_urls=len({p['source_url'] for i,p in enumerate(pairs) if both[i]}))
    return dict(score_a=score_a,score_b=score_b,delta_norm=norms_all,predictions=predictions,both_correct=both,**indicators)

def population_summary(v,pairs,mask,layer,bootstrap=True):
    ix=np.flatnonzero(mask)
    if not len(ix):return None
    margin=v['score_b'][ix,layer]-v['score_a'][ix,layer];hit=v['donor_exact'][ix,layer].astype(float)
    values=np.column_stack((margin[:,2]-margin[:,0],margin[:,2]-margin[:,5:9].mean(1),hit[:,2],hit[:,0],hit[:,5:9].mean(1),hit[:,4],margin[:,2]-margin[:,4]));m=values.mean(0)
    out=dict(count=len(ix),query_delta_margin=float(m[0]),query_minus_random_margin=float(m[1]),query_donor_exact_rate=float(m[2]),natural_a_donor_exact_rate=float(m[3]),random_donor_exact_rate=float(m[4]),context_donor_exact_rate=float(m[5]),query_minus_context_margin=float(m[6]),query_minus_natural_donor_rate=float(m[2]-m[3]),query_minus_random_donor_rate=float(m[2]-m[4]))
    out['conditions']={c:{name:float(v[name][ix,layer,ci].mean()) for name in ('donor_exact','recipient_exact','donor_inclusion','null_prediction','extra_or_wrong','donor_natural_output_match','delta_norm')} for ci,c in enumerate(CONDS)}
    if bootstrap:
        urls=sorted({pairs[i]['source_url'] for i in ix});lookup={u:i for i,u in enumerate(urls)};gid=np.asarray([lookup[pairs[i]['source_url']] for i in ix]);draws=np.random.default_rng(1729).integers(len(urls),size=(2000,len(urls)));counts=np.zeros((2000,len(urls)),dtype=np.int32)
        np.add.at(counts,(np.repeat(np.arange(2000),len(urls)),draws.ravel()),1)
        weights=counts[:,gid].astype(float);means=(weights@values)/weights.sum(1)[:,None]
        stats={'query_delta_margin':means[:,0],'query_minus_random_margin':means[:,1],'query_donor_exact_rate':means[:,2],'query_minus_natural_donor_rate':means[:,2]-means[:,3],'query_minus_random_donor_rate':means[:,2]-means[:,4],'query_minus_context_margin':means[:,6]}
        out['source_url_bootstrap_ci95']={name:np.quantile(x,[.025,.975]).tolist() for name,x in stats.items()};out['bootstrap_groups']=len(urls);out['bootstrap_replicates']=2000
    return out

def analysis_audit(a,v,pairs,prep):
    saved=a.read(OUT/'summary.json');a.equal(saved['confirmatory'],False,'DEV remains exploratory');a.equal(saved['test_inference'],False,'analysis no TEST');compare(a,saved['coverage'],prep['coverage'],'coverage summary')
    rows_path=OUT/'per_pair_metrics.jsonl';a.file(rows_path);n=len(pairs);seen=set()
    with rows_path.open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line);i,l=int(r['pair_index']),int(r['layer']);ci=CONDS.index(r['condition']);key=(i,l,ci);a.check(key not in seen,'unique per-pair row');seen.add(key);p=pairs[i]
            a.equal(r['id'],p['id'],'metric row id');a.equal(r['source_url'],p['source_url'],'metric row source');a.near(r['score_a'],v['score_a'][i,l,ci],'independent spanA score');a.near(r['score_b'],v['score_b'][i,l,ci],'independent spanB score');a.equal(r['prediction'],v['predictions'][i][l*9+ci],'brute-force independent decoded output');a.equal(r['natural_both_correct'],bool(v['both_correct'][i]),'both-correct definition')
            for field in ('donor_exact','recipient_exact','donor_inclusion','null_prediction','extra_or_wrong','donor_natural_output_match'):a.equal(r[field],bool(v[field][i,l,ci]),'independent '+field)
            a.near(r['delta_norm'],v['delta_norm'][i,l,ci],'recorded norm aligned')
    a.equal(len(seen),n*7*9,'all pair/layer/condition rows present')
    layers=[];qualifying=[]
    for layer in range(7):
        allpop=population_summary(v,pairs,np.ones(n,bool),layer);both=population_summary(v,pairs,v['both_correct'],layer);item=dict(layer=layer,all_eligible=allpop,both_correct=both,both_correct_urls=len({p['source_url'] for i,p in enumerate(pairs) if v['both_correct'][i]}))
        if 1<=layer<=5:
            ok=both is not None and both['count']>=100 and item['both_correct_urls']>=50 and allpop['query_minus_random_margin']>0 and both['query_minus_natural_donor_rate']>=.10 and both['query_minus_random_donor_rate']>=.05;item['development_gate_passed']=bool(ok)
            if ok:qualifying.append(item)
        compare(a,saved['layers'][layer],item,'independent layer'+str(layer)+' statistics and URL bootstrap');layers.append(item)
        strata=a.read(OUT/f'strata_layer{layer}.json');computed={}
        for key in ('role_direction','event_type','query_length','answer_order'):
            labels=[{'role_direction':p['role_a']+'=>'+p['role_b'],'event_type':p['event_type'],'query_length':str(len(p['role_positions'])),'answer_order':'A_before_B' if p['gold_a'][0]<p['gold_b'][0] else 'B_before_A'}[key] for p in pairs];computed[key]={label:population_summary(v,pairs,np.asarray(labels)==label,layer,False) for label in sorted(set(labels))}
        compare(a,strata,computed,'independent strata layer'+str(layer))
    chosen=sorted(qualifying,key=lambda x:(-x['all_eligible']['query_minus_random_margin'],x['layer']))[0] if qualifying else None
    a.equal(saved['selected_internal_layer'],None if chosen is None else chosen['layer'],'independent DEV selection');a.equal(saved['passed_development_gate'],chosen is not None,'independent DEV gate')
    a.derived['selected_internal_layer']=None if chosen is None else chosen['layer'];a.derived['layers']=layers

def main():
    a=Audit()
    try:
        protocol,prep,execution,complete,arr,pairs=check_preparation(a);v=raw_audit(a,execution,complete,arr,pairs);analysis_audit(a,v,pairs,prep)
    except Exception as exc:a.check(False,'audit exception',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
    for path,digest in list(a.hashes.items()):a.equal(sha(path),digest,'input unchanged during audit/'+path)
    result=dict(status='FAIL' if a.failed else 'PASS',checks=a.checks,failed_checks=a.failed,failures=a.failures,scope='DEV causal raw/output audit: complete eligible pairs, controls, immutable hashes, exact endpoint/replay/self/restore logits, saved norm consistency, independent exhaustive span decoder and all span margins, all condition metrics/strata, clustered bootstrap and selection.',input_sha256=a.hashes,derived=a.derived,timestamp_utc=datetime.now(timezone.utc).isoformat(),runtime=dict(device='CPU',production_modules_imported=False,transformer_forward=False,GPU_used=False),limitations=['Norm checks compare saved whole/per-token norms and target norms; native hidden vectors were not saved, so their bytes and random direction samples were not independently replayed. Prior source review checks implementation of the actual replacement.','Model-state invariance is checked from recorded state hashes and the selected checkpoint SHA; this audit does not rerun the encoder.','Data grouping/selection uses official DEV and its source URLs. DEV-selected intervals are exploratory and not independent TEST evidence.','Passing this implementation/statistics audit does not establish abstract role understanding, a unique circuit, publication novelty or a CS230 grade.'])
    path=OUT/'independent_verification.json';path.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+'\n',encoding='utf-8');print(json.dumps(dict(status=result['status'],checks=a.checks,failed=a.failed,first_failures=a.failures[:3],selected=a.derived.get('selected_internal_layer'),output=str(path)),ensure_ascii=False,default=str));return 1 if a.failed else 0

if __name__=='__main__':raise SystemExit(main())
