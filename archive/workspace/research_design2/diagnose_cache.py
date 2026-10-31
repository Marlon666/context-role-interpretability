"""DEV-only cache numerical diagnostic after first-run engineering failure."""
import json
import torch
import engine as em
from pathlib import Path
root=Path(__file__).resolve().parent
p=em.read(root/'protocol.json')
e=em.Engine(p);e.load(root/'checkpoints/main_only_s17_step300.pt')
pool={r['id']:r for r in [json.loads(s) for s in (root/'data/dev.jsonl').read_text(encoding='utf-8').splitlines()]}
sample=em.read(root/'data/positive_control_sample.json')
print(json.dumps(sample)[:400],flush=True)
ids=[x['id'] for x in sample]
rows=[pool[i] for i in ids[:4]]
before=e.weight_hash();records=[]
with torch.inference_mode():
  for dtype in (torch.bfloat16,torch.float32):
    for param in e.model.parameters():
      if not param.requires_grad:param.data=param.data.to(dtype=dtype)
    for r in rows:
      inp,ctx,enc=e.encode([r]);q=enc[0]['prefix_length'];n=enc[0]['tokens']
      for name in ('base','full','context_only','answer_only'):
        spec=em.SPECS[name];e.gates(ctx,spec);reference=e.forward_logits(inp)
        prefix={k:v[:,:q] for k,v in inp.items()};e.gates(ctx[:,:q],spec)
        past=e.model.model(**prefix,use_cache=True).past_key_values
        suffix={'input_ids':inp['input_ids'][:,q:],'attention_mask':inp['attention_mask'],
          'position_ids':inp['position_ids'][:,q:],'past_key_values':past,'cache_position':torch.arange(q,n,device='cuda')}
        e.gates(ctx[:,q:],spec)
        h=e.model.model(**suffix,use_cache=True).last_hidden_state[:,-1];logits=e.model.lm_head(h).float()
        rec={'id':r['id'],'dtype':str(dtype),'spec':name,
          'max_candidate_difference':float((logits[:,e.labels]-reference[:,e.labels]).abs().max()),
          'full_argmax':int(reference.argmax(-1)),'cache_argmax':int(logits.argmax(-1)),
          'full_abc':reference[:,e.labels].cpu().tolist(),'cache_abc':logits[:,e.labels].cpu().tolist()}
        records.append(rec);print(json.dumps(rec),flush=True)
    del past,logits,reference,h
  for param in e.model.parameters():
    if not param.requires_grad:param.data=param.data.to(dtype=torch.bfloat16)
after=e.weight_hash()
em.save(root/'results/cache_diagnostic.json',{'records':records,'base_hash_before':before,'base_hash_after':after,
 'original_weights_identical':before==after,'scope':'DEV numerical diagnostic, not substantive experiment'})
