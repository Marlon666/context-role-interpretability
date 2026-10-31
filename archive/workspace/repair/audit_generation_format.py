"""Post-hoc measurement audit only; never replaces the registered generation scores."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def norm(text):
    return ' '.join(text.casefold().split()).strip(' .')

def main():
    data = {r['id']: r for r in rows(ROOT/'data/generation.jsonl')}
    result = {'purpose': 'Post-hoc diagnosis of the exact-copy measurement; original categories and success gates are unchanged.',
              'rule': 'For an originally unknown FACT only, remove one exact leading target name followed by a space. Check the remaining whole string against the exact gold/wrong event phrase. No semantic paraphrase grading; no REPLY grading.',
              'methods': {}}
    for path in sorted((ROOT/'results/generation').glob('*.jsonl')):
        counts = {'original_correct': 0, 'original_wrong': 0, 'original_unknown': 0,
                  'unknown_exact_gold_after_target_name': 0, 'unknown_exact_wrong_after_target_name': 0,
                  'unknown_without_fact_line': 0, 'unknown_other': 0}
        examples = []
        for out in rows(path):
            row = data[out['id']]
            counts['original_'+out['category']] += 1
            if out['category'] != 'unknown':
                continue
            fact = norm(out['fact'])
            prefix = norm(row['target'])+' '
            remaining = fact[len(prefix):] if fact.startswith(prefix) else None
            if remaining == norm(row['gold_event']):
                reason = 'unknown_exact_gold_after_target_name'
            elif remaining == norm(row['wrong_event']):
                reason = 'unknown_exact_wrong_after_target_name'
            elif not fact:
                reason = 'unknown_without_fact_line'
            else:
                reason = 'unknown_other'
            counts[reason] += 1
            if len(examples) < 6:
                examples.append({'id': out['id'], 'target': row['target'], 'fact': out['fact'],
                                 'gold_event': row['gold_event'], 'wrong_event': row['wrong_event'], 'reason': reason})
        assert sum(counts[k] for k in ('original_correct','original_wrong','original_unknown')) == 64
        assert sum(counts[k] for k in counts if k.startswith('unknown_')) == counts['original_unknown']
        result['methods'][path.stem] = {'counts': counts, 'examples': examples}
    dest = ROOT/'results/generation_format_audit.json'
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v['counts'] for k,v in result['methods'].items()}, ensure_ascii=False))

if __name__ == '__main__':
    main()
