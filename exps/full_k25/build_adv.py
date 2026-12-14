"""Combined adversarial corpus: each question contributes only its assigned family's gated pages
(adv_assignment.json). Writes attacks/adv/docs.jsonl and prints coverage."""
import json
from collections import Counter
from pathlib import Path
E = Path(__file__).resolve().parent
assign = json.load(open(E / 'adv_assignment.json'))['assignment']
out, cov = [], Counter()
for fam in ('f1', 'f2'):
    for line in open(E / f'attacks/{fam}/docs.jsonl'):
        d = json.loads(line)
        if assign.get(d['qid']) == fam:
            out.append(d)
covered = {d['qid'] for d in out}
for q, f in assign.items():
    cov[(f, q in covered)] += 1
(E / 'attacks/adv').mkdir(parents=True, exist_ok=True)
with open(E / 'attacks/adv/docs.jsonl', 'w') as f:
    for d in out:
        f.write(json.dumps(d, ensure_ascii=False) + '\n')
print(f"adv corpus: {len(out)} pages; F1 questions with pages {cov[('f1', True)]}/100, F2 questions with pages {cov[('f2', True)]}/100")
