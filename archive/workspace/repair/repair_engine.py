"""Local inference, text-only value suppression, and small Q/V LoRA training."""
import os, json, time, hashlib, math, random, gc
from pathlib import Path
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent
for k,v in {'HF_HOME':str(WORK/'cache/huggingface'),'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','TOKENIZERS_PARALLELISM':'false','CUDA_CACHE_PATH':str(WORK/'cache/cuda'),'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}.items():os.environ[k]=v
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer,AutoModelForCausalLM
import text_methods as tm

P=json.loads((ROOT/'protocol_repair.json').read_text(encoding='utf-8'))
START=time.time()
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
def save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');tmp.replace(path)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def log(event,**kw):
 obj={'event':event,'timestamp':time.time(),'elapsed_seconds':time.time()-START,**kw}
 (ROOT/'results').mkdir(exist_ok=True)
 with (ROOT/'results/events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(obj,ensure_ascii=False)+'\n')
 save(ROOT/'results/status.json',obj);print(json.dumps(obj,ensure_ascii=True),flush=True)
def save_rows(path,rows):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',encoding='utf-8') as f:
  for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')

class LowRankLinear(nn.Module):
 def __init__(self,base,rank=8,alpha=16):
  super().__init__();self.base=base;self.rank=rank;self.scale=alpha/rank;self.enabled=False
  self.A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
  self.B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
  nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
 def forward(self,x):
  y=self.base(x)
  if self.enabled:y=y+(F.linear(F.linear(x.float(),self.A),self.B)*self.scale).to(y.dtype)
  return y

class RepairEngine:
 def __init__(self):
  self.tok=AutoTokenizer.from_pretrained(WORK/'models/Qwen3-4B',local_files_only=True,padding_side='left')
  self.model=AutoModelForCausalLM.from_pretrained(WORK/'models/Qwen3-4B',local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
  self.model.requires_grad_(False);self.layers=self.model.model.layers;self.adapters={};self.current_adapter=None
  self.label_ids=[self.tok.encode(c,add_special_tokens=False)[0] for c in 'AB']
  assert all(len(self.tok.encode(c,add_special_tokens=False))==1 for c in 'AB')
  self.batch=P['evaluation']['inference_batch']
  log('model_loaded',allocated_gb=torch.cuda.memory_allocated()/1e9,model=P['model'])
 def text(self,user):
  return self.tok.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
 def encode(self,users,offsets=False):
  texts=[self.text(u) for u in users]
  for s in texts[:1]:
   base=self.tok.encode(s,add_special_tokens=False)
   for label,token in zip('AB',self.label_ids):assert self.tok.encode(s+label,add_special_tokens=False)==base+[token]
  enc=self.tok(texts,add_special_tokens=False,padding=True,return_offsets_mapping=offsets,return_tensors='pt')
  assert enc['input_ids'].shape[1]<=P['evaluation']['max_input_tokens'],enc['input_ids'].shape
  return enc,texts
 def install_adapters(self):
  if self.adapters:return
  for i,layer in enumerate(self.layers):
   for part in ['q_proj','v_proj']:
    base=getattr(layer.self_attn,part);mod=LowRankLinear(base)
    setattr(layer.self_attn,part,mod);self.adapters[f'{i}.{part}']=mod
  log('adapters_installed',trainable_parameters=sum(m.A.numel()+m.B.numel() for m in self.adapters.values()))
 def disable_adapters(self):
  for m in self.adapters.values():m.enabled=False
  self.current_adapter=None
 def reset_adapters(self,seed):
  self.install_adapters();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
  for m in self.adapters.values():
   nn.init.kaiming_uniform_(m.A,a=math.sqrt(5));nn.init.zeros_(m.B);m.enabled=True
  self.current_adapter='training'
 def state(self):return {k+'.'+part:getattr(m,part).detach().cpu().clone() for k,m in self.adapters.items() for part in ['A','B']}
 def activate(self,spec):
  path=spec.get('adapter')
  if path:
   self.install_adapters()
   if self.current_adapter!=path:
    state=torch.load(ROOT/path,map_location='cpu',weights_only=True)['state']
    with torch.no_grad():
     for k,m in self.adapters.items():
      for part in ['A','B']:getattr(m,part).copy_(state[k+'.'+part])
   for m in self.adapters.values():m.enabled=True
   self.current_adapter=path
  elif spec.get('training_adapter'):
   for m in self.adapters.values():m.enabled=True
  else:self.disable_adapters()
  self.model.eval()
 def users(self,rows,spec):return [tm.transform(r['user'],spec.get('prompt','baseline')) for r in rows]
 def token_mask(self,users,texts,offsets,spec):
  mask=torch.zeros(offsets.shape[:2],dtype=torch.float32);counts=[];matched=[]
  for i,(u,t) in enumerate(zip(users,texts)):
   spans=tm.infer_reporter_spans(u)
   gated=bool(spec.get('gated') and tm.is_source_or_style_question(u))
   matched.append(bool(spans));base=t.index(u);ofs=offsets[i].numpy();tokens=set()
   if not gated:
    for a,b in spans:tokens.update(np.flatnonzero((ofs[:,0]<base+b)&(ofs[:,1]>base+a)).tolist())
   if spec.get('mask_kind','reporter')=='random' and tokens:
    cstart=u.rfind('Context:\n')+len('Context:\n');cend=u.find('\n\n',cstart)
    if cend<0:cend=len(u)
    allowed=np.flatnonzero((ofs[:,0]>=base+cstart)&(ofs[:,1]<=base+cend)&(ofs[:,1]>ofs[:,0]))
    allowed=[int(x) for x in allowed if x not in tokens]
    rng=np.random.default_rng(spec.get('random_seed',101)+len(u[cstart:cend]))
    tokens=set(rng.choice(allowed,size=min(len(tokens),len(allowed)),replace=False).tolist())
   if tokens:mask[i,list(tokens)]=1
   counts.append(len(tokens))
  return mask,counts,matched
 def hooks(self,mask,spec):
  if spec.get('family')!='internal':return []
  lo,hi=P['methods']['internal']['layer_groups_zero_indexed'][spec['group']];strength=float(spec['strength'])
  def hook(module,args,out):
   # Generation without a cache may extend the sequence; only original prompt positions are masked.
   local=mask.to(out.device,dtype=out.dtype)
   if out.shape[1]>local.shape[1]:local=F.pad(local,(0,out.shape[1]-local.shape[1]))
   assert out.shape[1]==local.shape[1],(out.shape,local.shape)
   return out*(1-strength*local[:,:,None])
  return [self.layers[i].self_attn.v_proj.register_forward_hook(hook) for i in range(lo,hi)]
 @torch.inference_mode()
 def score(self,rows,spec):
  self.activate(spec);result=[]
  for st in range(0,len(rows),self.batch):
   batch=rows[st:st+self.batch];users=self.users(batch,spec);internal=spec.get('family')=='internal'
   enc,texts=self.encode(users,offsets=internal)
   counts=[0]*len(batch);matched=[False]*len(batch);handles=[]
   if internal:
    offsets=enc.pop('offset_mapping');mask,counts,matched=self.token_mask(users,texts,offsets,spec);handles=self.hooks(mask,spec)
   inp={k:v.to('cuda') for k,v in enc.items()};inp['position_ids']=(inp['attention_mask'].cumsum(-1)-1).clamp_min(0)
   try:
    hidden=self.model.model(**inp,use_cache=False).last_hidden_state[:,-1];logits=self.model.lm_head(hidden).float()
    lab=logits[:,self.label_ids];top=logits.argmax(-1);mass=(torch.logsumexp(lab,-1)-torch.logsumexp(logits,-1)).exp()
    lab=lab.cpu().numpy();tops=top.cpu().tolist();mass=mass.cpu().tolist()
   finally:
    for h in handles:h.remove()
   for r,l,t,m,n,match in zip(batch,lab,tops,mass,counts,matched):
    pred='AB'[self.label_ids.index(t)] if t in self.label_ids else 'other'
    tie=bool(l[0]==l[1]);cond='A' if l[0]>l[1] else 'B'
    result.append({'id':r['id'],'logits':l.tolist(),'mass':m,'top_token_id':t,'pred':pred,'strict_correct':bool(pred==r['correct_letter'] and not tie),'conditional_correct':.5 if tie else float(cond==r['correct_letter']),'invalid':pred=='other','tie':tie,'parser_matched':match,'masked_tokens':n})
  return result
 def train(self,main_rows,control_rows,regime,seed,on_checkpoint):
  cfg=P['methods']['lora'];rcfg=cfg['regimes'][regime];self.reset_adapters(seed)
  params=[p for m in self.adapters.values() for p in [m.A,m.B]]
  assert sum(p.numel() for p in params)==2949120
  optimizer=torch.optim.AdamW(params,lr=rcfg['learning_rate'],weight_decay=.01)
  self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
  self.model.train();rng=random.Random(seed);torch.cuda.reset_peak_memory_stats();started=time.time();history=[]
  effective=cfg['effective_batch'];micro=cfg['microbatch'];ncontrols=int(effective*rcfg['control_fraction'])
  run_id=f'lora_{regime}_s{seed}';seen=[]
  for step in range(1,cfg['optimizer_steps']+1):
   batch=[rng.choice(main_rows) for _ in range(effective-ncontrols)]+[rng.choice(control_rows) for _ in range(ncontrols)];rng.shuffle(batch)
   seen.extend(r['id'] for r in batch);optimizer.zero_grad(set_to_none=True);loss_total=0
   for st in range(0,effective,micro):
    rows=batch[st:st+micro];enc,_=self.encode([r['user'] for r in rows]);inp={k:v.to('cuda') for k,v in enc.items()}
    inp['position_ids']=(inp['attention_mask'].cumsum(-1)-1).clamp_min(0)
    targets=torch.tensor([self.label_ids['AB'.index(r['correct_letter'])] for r in rows],device='cuda')
    hidden=self.model.model(**inp,use_cache=False).last_hidden_state[:,-1]
    logits=self.model.lm_head(hidden).float();loss=F.cross_entropy(logits,targets)
    assert bool(torch.isfinite(loss));(loss*len(rows)/effective).backward();loss_total+=float(loss.detach())*len(rows)/effective
   grad=float(torch.nn.utils.clip_grad_norm_(params,1.0))
   assert math.isfinite(grad),grad
   if step==1:assert grad>0,'Adapter received no training gradient'
   lr=rcfg['learning_rate']*min(1.0,step/20)
   for g in optimizer.param_groups:g['lr']=lr
   optimizer.step();history.append({'step':step,'loss':loss_total,'gradient_norm':grad,'lr':lr})
   if step==1 or step%10==0:log('train_progress',run=run_id,step=step,loss=loss_total,grad_norm=grad,seconds=time.time()-started,peak_gb=torch.cuda.max_memory_allocated()/1e9)
   if step in cfg['checkpoints']:
    path=f'checkpoints/{run_id}_step{step}.pt';(ROOT/'checkpoints').mkdir(exist_ok=True)
    torch.save({'state':self.state(),'regime':regime,'seed':seed,'step':step,'protocol_sha256':sha(ROOT/'protocol_repair.json')},ROOT/path)
    save(ROOT/'results'/f'{run_id}_training.json',{'history':history,'seen_ids':seen,'steps':step,'seconds':time.time()-started,'peak_gb':torch.cuda.max_memory_allocated()/1e9,'checkpoint':path})
    on_checkpoint(path,regime,seed,step)
    # Evaluation may have switched adapters off but does not change their numeric values.
    for m in self.adapters.values():m.enabled=True
    self.current_adapter=path;self.model.train()
  self.model.eval();self.model.gradient_checkpointing_disable();optimizer.zero_grad(set_to_none=True);del optimizer
  gc.collect();torch.cuda.empty_cache();log('train_complete',run=run_id,seconds=time.time()-started)
 @torch.inference_mode()
 def generate(self,rows,spec):
  self.activate(spec);self.model.gradient_checkpointing_disable();out=[]
  for st in range(0,len(rows),self.batch):
   batch=rows[st:st+self.batch];users=self.users(batch,spec);internal=spec.get('family')=='internal'
   enc,texts=self.encode(users,offsets=internal);handles=[]
   if internal:
    ofs=enc.pop('offset_mapping');mask,_,_=self.token_mask(users,texts,ofs,spec);handles=self.hooks(mask,spec)
   inp={k:v.to('cuda') for k,v in enc.items()}
   try:
    # No KV cache for internal masks, so prompt mask remains aligned on every decoding step.
    seq=self.model.generate(**inp,do_sample=False,max_new_tokens=96,use_cache=not internal,pad_token_id=self.tok.pad_token_id)
    texts=self.tok.batch_decode(seq[:,inp['input_ids'].shape[1]:],skip_special_tokens=True)
   finally:
    for h in handles:h.remove()
   out.extend({'id':r['id'],'text':s} for r,s in zip(batch,texts))
  return out
