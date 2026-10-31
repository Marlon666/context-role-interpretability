"""Train Q/V LoRA, then factor its updates by complete context/answer stages."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent; WORK=ROOT.parent
for k,v in {'HF_HOME':str(WORK/'cache/huggingface'),'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
            'TOKENIZERS_PARALLELISM':'false','CUDA_CACHE_PATH':str(WORK/'cache/cuda'),'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}.items(): os.environ[k]=v
import gc, hashlib, json, math, time
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False
OUT=ROOT/'results'

def save(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

def rows_save(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def log(event,**kw):
    obj={'event':event,'time':time.time(),**kw};save(OUT/'status.json',obj)
    with (OUT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(obj,ensure_ascii=False)+'\n')
    print(json.dumps(obj,ensure_ascii=True),flush=True)

class LoRA(nn.Module):
    def __init__(self,base,part):
        super().__init__();self.base=base;self.part=part;self.enabled=False;self.gate=None;self.scale=2.
        self.A=nn.Parameter(torch.empty(8,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.B=nn.Parameter(torch.zeros(base.out_features,8,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
    def forward(self,x):
        y=self.base(x)
        if self.enabled:
            delta=F.linear(F.linear(x.float(),self.A),self.B)*self.scale
            if self.gate is not None:
                assert self.gate.shape==x.shape[:2],(self.gate.shape,x.shape)
                delta=delta*self.gate[:,:,None]
            y=y+delta.to(y.dtype)
        return y

SPECS={
 'base':{'c':0.,'q':0.,'v':0.}, 'full':{'c':1.,'q':1.,'v':1.},
 'context_only':{'c':1.,'q':0.,'v':0.}, 'answer_only':{'c':0.,'q':1.,'v':1.},
 'answer_q_only':{'c':0.,'q':1.,'v':0.},'answer_v_only':{'c':0.,'q':0.,'v':1.},
 'restore_answer_q':{'c':1.,'q':0.,'v':1.},'restore_answer_v':{'c':1.,'q':1.,'v':0.},
 **{f'scale_{s}':{'c':s,'q':s,'v':s} for s in (.25,.5,.75)}
}

class Engine:
    def __init__(self,p):
        self.p=p;self.tok=AutoTokenizer.from_pretrained(WORK/p['model'],local_files_only=True,padding_side='left')
        self.model=AutoModelForCausalLM.from_pretrained(WORK/p['model'],local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
        self.model.requires_grad_(False);self.layers=self.model.model.layers;self.adapters={};self.loaded=None;self.encoding={}
        for i,layer in enumerate(self.layers):
            for part in ('q_proj','v_proj'):
                mod=LoRA(getattr(layer.self_attn,part),part[0]);setattr(layer.self_attn,part,mod);self.adapters[f'{i}.{part}']=mod
        self.params=[p for m in self.adapters.values() for p in (m.A,m.B)]
        assert sum(x.numel() for x in self.params)==p['training']['lora']['trainable_parameters']
        self.labels=[self.tok.encode(c,add_special_tokens=False)[0] for c in 'ABC']
        assert all(self.tok.encode(c,add_special_tokens=False)==[i] for c,i in zip('ABC',self.labels))
        self.micro=8;self.checkpointing=False
        log('model_loaded',base_parameters=sum(x.numel() for x in self.model.parameters() if not x.requires_grad),adapter_parameters=sum(x.numel() for x in self.params))

    def weight_hash(self):
        h=hashlib.sha256()
        for name,p in self.model.named_parameters():
            if not p.requires_grad:h.update(name.encode());h.update(p.detach().view(torch.uint8).cpu().numpy().tobytes())
        return h.hexdigest()

    def tokenize(self,r):
        if r['id'] in self.encoding:return self.encoding[r['id']]
        text=self.tok.apply_chat_template([{'role':'user','content':r['user']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        e=self.tok(text,add_special_tokens=False,return_offsets_mapping=True)
        boundary=text.index(r['user'])+r['question_start'];ofs=e['offset_mapping']
        assert not any(a<boundary<b for a,b in ofs),'Question boundary splits a token'
        q=next(i for i,(a,b) in enumerate(ofs) if a>=boundary and b>a)
        assert 0<q<len(e['input_ids'])<=self.p['evaluation']['max_tokens']
        assert self.tok.encode(text+'A',add_special_tokens=False)==e['input_ids']+[self.labels[0]]
        value={'input_ids':e['input_ids'],'prefix_length':q,'tokens':len(e['input_ids'])}
        self.encoding[r['id']]=value;return value

    def encode(self,rows):
        ee=[self.tokenize(r) for r in rows];length=max(e['tokens'] for e in ee)
        ids=[];mask=[];ctx=[]
        for e in ee:
            pad=length-e['tokens'];ids.append([self.tok.pad_token_id]*pad+e['input_ids'])
            mask.append([0]*pad+[1]*e['tokens']);ctx.append([True]*(pad+e['prefix_length'])+[False]*(e['tokens']-e['prefix_length']))
        ids=torch.tensor(ids,device='cuda');mask=torch.tensor(mask,device='cuda')
        inputs={'input_ids':ids,'attention_mask':mask,'position_ids':(mask.cumsum(-1)-1).clamp_min(0)}
        return inputs,torch.tensor(ctx,device='cuda'),ee

    def gates(self,context,spec,force=False,ordinary=False):
        for mod in self.adapters.values():
            mod.enabled=force or bool(spec['c'] or spec[mod.part])
            mod.gate=None if ordinary else torch.where(context,float(spec['c']),float(spec[mod.part])).float()

    def reset(self,seed):
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        for mod in self.adapters.values():
            nn.init.kaiming_uniform_(mod.A,a=math.sqrt(5));nn.init.zeros_(mod.B)
        self.loaded=None

    def state(self):return {k+'.'+name:getattr(m,name).detach().cpu().clone() for k,m in self.adapters.items() for name in ('A','B')}
    def load(self,path):
        if str(path)==self.loaded:return
        s=torch.load(path,map_location='cpu',weights_only=True)
        with torch.no_grad():
            for k,m in self.adapters.items():
                for name in ('A','B'):getattr(m,name).copy_(s['state'][k+'.'+name])
        self.loaded=str(path)

    def forward_logits(self,inputs):
        h=self.model.model(**inputs,use_cache=False).last_hidden_state[:,-1]
        return self.model.lm_head(h).float()

    @torch.inference_mode()
    def score(self,rows,spec=None,force=False,ordinary=False):
        spec=SPECS['base'] if spec is None else spec;out=[];self.model.eval()
        for start in range(0,len(rows),self.p['evaluation']['batch']):
            batch=rows[start:start+self.p['evaluation']['batch']];inputs,ctx,_=self.encode(batch)
            self.gates(ctx,spec,force,ordinary);logits=self.forward_logits(inputs)
            candidate=logits[:,self.labels];top=logits.argmax(-1).cpu().tolist();cs=candidate.cpu().tolist()
            masses=(candidate.logsumexp(-1)-logits.logsumexp(-1)).exp().cpu().tolist()
            for r,t,l,mass in zip(batch,top,cs,masses):
                pred='ABC'[self.labels.index(t)] if t in self.labels else 'other';tie=sum(v==max(l) for v in l)>1
                pe=r['option_event_indices']['ABC'.index(pred)] if pred!='other' else None
                out.append({'id':r['id'],'pred':pred,'strict_correct':pred==r['correct_letter'] and not tie,'invalid':pred=='other',
                            'tie':tie,'logits':l,'mass':mass,'top_token_id':t,'pred_event_index':pe})
            if start==0 or (start//self.p['evaluation']['batch']+1)%100==0:
                log('score_progress',done=min(start+self.p['evaluation']['batch'],len(rows)),total=len(rows),spec=spec)
        return out

    def backward_examples(self,rows,weight):
        total=0.
        for start in range(0,len(rows),self.micro):
            chunk=rows[start:start+self.micro];inp,ctx,_=self.encode(chunk);self.gates(ctx,SPECS['full'])
            logits=self.forward_logits(inp);target=torch.tensor([self.labels['ABC'.index(r['correct_letter'])] for r in chunk],device='cuda')
            loss=F.cross_entropy(logits,target);assert bool(torch.isfinite(loss))
            (loss*weight*len(chunk)/len(rows)).backward();total+=float(loss.detach())*len(chunk)/len(rows)
        return total

    def preflight_training(self,main,aux):
        attempts=[]
        for micro,checkpoint in ((8,False),(4,False),(2,False),(2,True)):
            self.micro=micro;self.checkpointing=checkpoint;self.reset(991)
            if checkpoint:self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            else:self.model.gradient_checkpointing_disable()
            self.model.train();torch.cuda.reset_peak_memory_stats();started=time.time()
            try:
                for p in self.params:p.grad=None
                a=self.backward_examples(main,1.);b=self.backward_examples(aux,1.)
                norm=float(torch.nn.utils.clip_grad_norm_(self.params,1.));assert norm>0 and math.isfinite(norm)
                peak=torch.cuda.max_memory_allocated()/1e9
                attempts.append({'microbatch':micro,'checkpointing':checkpoint,'peak_gb':peak,'seconds':time.time()-started,'main_loss':a,'aux_loss':b,'grad_norm':norm})
                if peak<=26.:break
            except torch.OutOfMemoryError:
                attempts.append({'microbatch':micro,'checkpointing':checkpoint,'oom':True})
            finally:
                for p in self.params:p.grad=None
                gc.collect();torch.cuda.empty_cache()
        else:raise RuntimeError('No safe training microbatch found')
        self.model.eval();save(OUT/'training_preflight.json',{'microbatch':self.micro,'checkpointing':self.checkpointing,'attempts':attempts})
        log('training_preflight',microbatch=self.micro,checkpointing=self.checkpointing,peak_gb=peak)

    def train(self,arm,seed,schedule,row_index,on_checkpoint):
        run=f'{arm}_s{seed}';final=ROOT/'checkpoints'/f'{run}_step300.pt'
        if final.exists() and (OUT/f'{run}_training.json').exists():
            old=read(OUT/f'{run}_training.json')
            if old.get('complete'):log('reuse_training',run=run);return final
        self.reset(seed);self.model.train()
        initial=ROOT/'checkpoints'/f'{run}_initial.pt';initial.parent.mkdir(exist_ok=True)
        torch.save({'state':self.state(),'arm':arm,'seed':seed,'step':0,'protocol_sha256':digest(ROOT/'protocol.json')},initial)
        if self.checkpointing:self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        else:self.model.gradient_checkpointing_disable()
        optimizer=torch.optim.AdamW(self.params,lr=self.p['training']['learning_rate'],weight_decay=.01)
        history=[];started=time.time();torch.cuda.reset_peak_memory_stats();budget={'main_examples':0,'aux_examples':0,'main_tokens':0,'aux_tokens':0}
        for step,entry in enumerate(schedule,1):
            optimizer.zero_grad(set_to_none=True);main=[row_index[i] for i in entry['main']]
            ml=self.backward_examples(main,1.);al=None
            if arm!='main_only':
                aux=[row_index[i] for i in entry[arm]];al=self.backward_examples(aux,1.)
                budget['aux_examples']+=len(aux);budget['aux_tokens']+=sum(self.tokenize(r)['tokens'] for r in aux)
            budget['main_examples']+=len(main);budget['main_tokens']+=sum(self.tokenize(r)['tokens'] for r in main)
            norm=float(torch.nn.utils.clip_grad_norm_(self.params,1.));assert math.isfinite(norm)
            lr=self.p['training']['learning_rate']*min(1.,step/self.p['training']['warmup_steps'])
            for g in optimizer.param_groups:g['lr']=lr
            optimizer.step();history.append({'step':step,'main_loss':ml,'aux_loss':al,'grad_norm':norm,'lr':lr})
            if step==1 or step%25==0:log('train_progress',run=run,step=step,main_loss=ml,aux_loss=al,seconds=time.time()-started,peak_gb=torch.cuda.max_memory_allocated()/1e9)
            if step in self.p['training']['checkpoints']:
                path=ROOT/'checkpoints'/f'{run}_step{step}.pt';path.parent.mkdir(exist_ok=True)
                torch.save({'state':self.state(),'arm':arm,'seed':seed,'step':step,'protocol_sha256':digest(ROOT/'protocol.json')},path)
                save(OUT/f'{run}_training.json',{'complete':step==300,'steps':step,'history':history,'budget':budget,'seconds':time.time()-started,
                     'initial_checkpoint':str(initial),'initial_checkpoint_sha256':digest(initial),
                     'peak_gb':torch.cuda.max_memory_allocated()/1e9,'microbatch':self.micro,'checkpointing':self.checkpointing,'checkpoint':str(path),'checkpoint_sha256':digest(path)})
                self.model.eval();self.model.gradient_checkpointing_disable();on_checkpoint(path,arm,seed,step)
                self.model.train()
                if self.checkpointing:self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.model.eval();self.model.gradient_checkpointing_disable();optimizer.zero_grad(set_to_none=True);del optimizer
        gc.collect();torch.cuda.empty_cache();self.loaded=str(final);log('train_complete',run=run,seconds=time.time()-started,**budget)
        return final

    @torch.no_grad()
    def positive_controls(self,rows,tag):
        """All-prefix coverage plus independent explicit cached continuation check."""
        self.model.eval();self.model.gradient_checkpointing_disable();sample=rows[:16]
        base=self.score(sample,SPECS['base']);zero=self.score(sample,SPECS['base'],force=True)
        full=self.score(sample,SPECS['full']);one=self.score(sample,SPECS['full'],ordinary=True)
        assert base==zero and full==one
        inp,ctx,_=self.encode(sample[:4]);valid=ctx&inp['attention_mask'].bool();captured={}
        for name in ('base','answer_only','context_only','full'):
            self.gates(ctx,SPECS[name]);current={};handles=[]
            for i,l in enumerate(self.layers):
                for part in ('k_proj','v_proj'):
                    def hook(module,args,out,i=i,part=part):current[f'{i}.{part}']=out[valid].float().cpu().clone()
                    handles.append(getattr(l.self_attn,part).register_forward_hook(hook))
            try:self.forward_logits(inp)
            finally:
                for h in handles:h.remove()
            captured[name]=current
        eq0=all(torch.equal(captured['base'][k],captured['answer_only'][k]) for k in captured['base'])
        eq1=all(torch.equal(captured['context_only'][k],captured['full'][k]) for k in captured['full'])
        assert eq0 and eq1
        def state_digest():
            h=hashlib.sha256()
            for name,value in list(self.model.named_parameters())+list(self.model.named_buffers()):
                h.update(name.encode());h.update(str(value.dtype).encode())
                h.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
            return h.hexdigest()
        original_dtypes={name:param.dtype for name,param in self.model.named_parameters()}
        original_state_hash=state_digest()
        cached=[];cached_fp32=[]
        try:
          for precision in ('bfloat16','float32'):
            if precision=='float32':
                for param in self.model.parameters():
                    if not param.requires_grad:param.data=param.data.float()
            for r in sample[:4]:
              inp,ctx,enc=self.encode([r]);q=enc[0]['prefix_length'];n=enc[0]['tokens']
              for name in ('base','full','context_only','answer_only'):
                spec=SPECS[name];self.gates(ctx,spec);reference=self.forward_logits(inp)
                prefix={k:v[:,:q] for k,v in inp.items()};self.gates(ctx[:,:q],spec)
                past=self.model.model(**prefix,use_cache=True).past_key_values
                suffix={'input_ids':inp['input_ids'][:,q:],'attention_mask':inp['attention_mask'],
                        'position_ids':inp['position_ids'][:,q:],'past_key_values':past,'cache_position':torch.arange(q,n,device='cuda')}
                self.gates(ctx[:,q:],spec)
                h=self.model.model(**suffix,use_cache=True).last_hidden_state[:,-1];logits=self.model.lm_head(h).float()
                diff=float((logits[:,self.labels]-reference[:,self.labels]).abs().max())
                record={'id':r['id'],'spec':name,'precision':precision,'max_candidate_logit_difference':diff,
                    'full_abc_logits':reference[:,self.labels].cpu().tolist()[0],
                    'cache_abc_logits':logits[:,self.labels].cpu().tolist()[0],
                    'full_argmax':int(reference.argmax(-1)),'cache_argmax':int(logits.argmax(-1)),
                    'same_prediction':int(reference.argmax(-1))==int(logits.argmax(-1))}
                if precision=='float32':
                    record['candidate_allclose']=bool(torch.allclose(logits[:,self.labels],reference[:,self.labels],atol=1e-4,rtol=1e-5))
                    assert record['candidate_allclose'] and record['same_prediction'],record
                    cached_fp32.append(record)
                else:cached.append(record)
                del past,h,logits
        finally:
            for name,param in self.model.named_parameters():param.data=param.data.to(dtype=original_dtypes[name])
        restored_state_hash=state_digest();assert restored_state_hash==original_state_hash,'Numerical audit changed model state'
        gc.collect();torch.cuda.empty_cache()
        result={'all_zero_equals_disabled':True,'all_one_equals_ordinary':True,'all36layer_prefix_kv_base_equals_answer_only':eq0,
                'all36layer_prefix_kv_context_only_equals_full':eq1,'explicit_cache_parity':cached,
                'explicit_cache_parity_fp32':cached_fp32,'fp32_tolerance':{'atol':1e-4,'rtol':1e-5},
                'precision_restoration_all_parameters_buffers_exact':True,
                'state_hash_before_precision_audit':original_state_hash,'state_hash_after_precision_audit':restored_state_hash,
                'bf16_cache_note':'Different kernel shapes can cause rounding differences; recorded, not asserted numerically identical. Main evaluations use the same whole-sequence computation throughout.',
                'ordinary_rows':len(sample)}
        save(OUT/f'positive_controls_{tag}.json',result);log('positive_controls_pass',tag=tag)
        return result
