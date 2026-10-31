import re, gc, time
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import get_linear_schedule_with_warmup
from common import *
from synthetic_cases import build

def normalize(s):
    return re.sub(r'\s+',' ',str(s)).strip().casefold()

def prepare():
    cached = ROOT/'data/natural_split.jsonl'
    if cached.exists():
        return pd.read_json(cached,lines=True)
    df = pd.read_csv(ROOT/'data/raw/interpretations-reddit.csv')
    raw_n = len(df)
    df['label'] = (df.level==2).astype(int)
    df['nr'] = df.response_post.map(normalize)
    df['nc'] = df.seeker_post.map(normalize)
    df['pair'] = [hashlib.sha256((a+'\0'+b).encode()).hexdigest() for a,b in zip(df.nc,df.nr)]
    conflicts = df.groupby('pair').label.nunique()
    bad = set(conflicts[conflicts>1].index)
    conflict_rows = int(df.pair.isin(bad).sum())
    df = df[~df.pair.isin(bad)].drop_duplicates('pair').reset_index(drop=True)
    parent=list(range(len(df)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[b]=a
    for col in ['sp_id','rp_id','nr','nc']:
        seen={}
        for i,v in enumerate(df[col]):
            if pd.isna(v): continue
            if v in seen: union(i,seen[v])
            else: seen[v]=i
    df['group']=[find(i) for i in range(len(df))]
    gs=GroupShuffleSplit(n_splits=1,test_size=.15,random_state=P['split_seed'])
    trainval,test=next(gs.split(df,df.label,df.group))
    sub=df.iloc[trainval]
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.15/.85,random_state=P['split_seed']+1).split(sub,sub.label,sub.group))
    df['split']='train'; df.loc[test,'split']='test'; df.loc[trainval[va],'split']='val'
    assert df.groupby('group').split.nunique().max()==1
    for col in ['sp_id','rp_id','nr','nc']:
        assert df.groupby(col).split.nunique().max()==1
    audit=dict(raw_rows=raw_n,duplicate_pairs=int(raw_n-len(df)-conflict_rows),
        conflict_rows_excluded=conflict_rows,retained_rows=len(df),groups=int(df.group.nunique()),
        largest_component=int(df.groupby('group').size().max()),
        counts=df.groupby(['split','label']).size().unstack(fill_value=0).to_dict('index'),
        leakage_checks='passed: seeker_id, response_id, normalized response, normalized context',
        deviations=['Source revision has 3084 rows, not proposal 3081.',
                    'Also group response IDs and exclude conflicting binary labels on identical pairs.'])
    df.drop(columns=['nr','nc']).to_json(cached,orient='records',lines=True,force_ascii=False)
    save_json(ROOT/'results/data_audit.json',audit)
    build(ROOT)
    log('data_prepared',**audit)
    return df

def lexical_baselines(df):
    dest=ROOT/'results/natural_lexical.json'
    if dest.exists(): return
    tr=df.split=='train'; va=df.split=='val'; te=df.split=='test'
    results={}
    for condition in ['response_only','response_context']:
        txt=df.response_post if condition=='response_only' else df.response_post+' [CTX] '+df.seeker_post
        vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=30000,sublinear_tf=True)
        x=vec.fit_transform(txt[tr]); xv=vec.transform(txt[va]); xt=vec.transform(txt[te])
        best=None
        for c in [.1,1.,10.]:
            clf=LogisticRegression(C=c,max_iter=1500,random_state=17).fit(x,df.loc[tr,'label'])
            m=metrics(df.loc[va,'label'],clf.decision_function(xv))
            if best is None or m['macro_f1']>best[0]: best=(m['macro_f1'],c,clf)
        results[condition]=dict(C=best[1],test=metrics(df.loc[te,'label'],best[2].decision_function(xt)))
    majority=int(df.loc[tr,'label'].mean()>=.5)
    results['majority']=metrics(df.loc[te,'label'],np.full(te.sum(),1. if majority else -1.))
    save_json(dest,results)

def train_one(df,condition,seed):
    tag=f'{condition}_{seed}'
    dest=ROOT/f'results/train_{tag}.json'
    if dest.exists():
        log('training_resume_skip',tag=tag); return
    check_time()
    ckpt=ROOT/'checkpoints'/tag
    data={s:df[df.split==s].to_dict('records') for s in ['train','val','test']}
    enc={s:encode(rows,condition) for s,rows in data.items()}
    labels={s:np.array([r['label'] for r in rows]) for s,rows in data.items()}
    model=model_at(seed=seed)
    opt=torch.optim.AdamW(model.parameters(),lr=P['learning_rate'],weight_decay=.01)
    nsteps=int(np.ceil(len(data['train'])/P['batch_size']))
    sched=get_linear_schedule_with_warmup(opt,int(.1*nsteps*P['epochs']),nsteps*P['epochs'])
    start=time.time(); best=-1.; history=[]; best_epoch=None
    for epoch in range(1,P['epochs']+1):
        check_time(); model.train(); rng=np.random.default_rng(seed+epoch)
        order=rng.permutation(len(data['train'])); losses=[]; epoch_start=time.time()
        for step,st in enumerate(range(0,len(order),P['batch_size'])):
            ix=order[st:st+P['batch_size']]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=model(**batch_inputs(enc['train'],ix),labels=torch.tensor(labels['train'][ix],device=DEVICE))
            out.loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step(); sched.step(); losses.append(float(out.loss.detach()))
        val_margin,_=predict(model,enc['val'])
        val=metrics(labels['val'],val_margin)
        rec=dict(epoch=epoch,loss=float(np.mean(losses)),validation=val,seconds=time.time()-epoch_start)
        history.append(rec); log('epoch_complete',tag=tag,**rec)
        if val['macro_f1']>best:
            best=val['macro_f1']; best_epoch=epoch; model.save_pretrained(ckpt,safe_serialization=True)
    del model,opt,sched; gc.collect(); torch.cuda.empty_cache()
    model=model_at(ckpt,seed)
    margin,_=predict(model,enc['test'])
    outdf=df[df.split=='test'][['pair','group','label']].copy(); outdf['margin']=margin
    outdf.to_csv(ROOT/f'results/predictions_{tag}.csv',index=False)
    swapped=[dict(r) for r in data['test']]
    permutation=np.roll(np.random.default_rng(123).permutation(len(swapped)),1)
    # A deterministic derangement of contexts; no new labels assigned.
    permutation=np.roll(np.arange(len(swapped)),max(1,len(swapped)//2))
    for i,r in enumerate(swapped): r['seeker_post']=data['test'][permutation[i]]['seeker_post']
    swap_margin,_=predict(model,encode(swapped,condition))
    result=dict(tag=tag,condition=condition,seed=seed,best_epoch=best_epoch,history=history,
        test=metrics(labels['test'],margin),seconds=time.time()-start,
        context_swap_sensitivity=dict(mean_abs_margin_change=float(np.abs(margin-swap_margin).mean()),
            prediction_flip_rate=float(np.mean((margin>0)!=(swap_margin>0))),
            note='Sensitivity only. No inherited gold labels on swapped contexts.'),
        truncation={s:dict(response_fraction=float(e['truncation'][:,0].mean()),context_fraction=float(e['truncation'][:,1].mean())) for s,e in enc.items()},
        implementation=dict(optimizer='AdamW',weight_decay=.01,warmup_fraction=.1,gradient_clip=1.,
                            training_precision='BF16 autocast',evaluation_precision='FP32',attention='sdpa'))
    save_json(dest,result); log('model_complete',tag=tag,test=result['test'],seconds=result['seconds'])
    del model; gc.collect(); torch.cuda.empty_cache()

def main():
    if not (ROOT/'results/compute_start.json').exists():
        save_json(ROOT/'results/compute_start.json',dict(timestamp=time.time()))
    df=prepare(); lexical_baselines(df)
    for seed in P['seeds']:
        for condition in P['training_conditions']:
            train_one(df,condition,seed)
    log('all_training_complete')

if __name__=='__main__': main()
