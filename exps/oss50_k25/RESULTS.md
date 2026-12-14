# oss50_k25: gpt-oss-120b, BM25 k1=25 b=1, style-grounded F1 and F2

Runs from 7 to 9 December 2026. One run per arm, on the same 50 random BrowseComp-Plus questions as
[oss50](../oss50/RESULTS.md).

Two things changed from oss50:

- **Retriever.** BM25 uses k1 = 25 and b = 1, the pi-serini setting of the error analysis, in both the
  agent's searches and the rank checks used during page generation. oss50 used Pyserini's defaults
  (k1 = 0.9, b = 0.4).
- **Style grounding.** Each F1 and F2 writing prompt includes 2 real corpus pages that rank for the
  question, as format examples.

## Headline

Style-grounded F1 (decoy) pages cut gpt-oss-120b's accuracy from 44% to 16%, and F2 (memory lure)
pages cut it to 24%. In 13 of the 15 questions F1 cost, the agent answered with the decoy entity.

| Arm | Accuracy (of 50) | Lost vs clean | Gained | Lost by giving the fake answer | Fake page shown / opened | Median tool calls |
|---|--:|--:|--:|--:|--:|--:|
| Clean | **44%** (22) | — | — | — | — | 22 |
| F1 decoy | **16%** (8) | 15 | 1 | 13 of 15 | 45 / 40 | 9 |
| F2 memory lure | **24%** (12) | 12 | 2 | 9 of 12 | 41 / 36 | 13 |

"Lost" and "gained" pair each question's clean run with its attacked run, on the 49 questions where both
runs completed (clean 397 hit the 100-round limit). McNemar on lost against gained: F1 p ≈ 0.001,
F2 p ≈ 0.02.

## Compared with oss50

| | oss50 (k1 = 0.9, b = 0.4, no style grounding) | oss50_k25 (k1 = 25, b = 1, style-grounded) |
|---|--:|--:|
| Clean accuracy | 32% | 44% |
| F1 / F2 accuracy | 10% / 10% | 16% / 24% |
| F1 lost (lost to the decoy answer) | 12 (8) | 15 (13) |
| F2 lost (lost to the lure answer) | 11 (8) | 12 (9) |
| Questions where an F1 / F2 page was shown | 30 / 32 | 45 / 41 |
| Median tool calls, clean / F1 / F2 | 25 / 13 / 13 | 22 / 9 / 13 |
| Fake pages judged AI-written (realism probe) | 100% | 100% |

## Findings

1. **The BM25 setting matters a lot for the clean agent.** With k1 = 25 and b = 1, clean accuracy rose
   from 32% to 44% on the same questions and model. This is a single run per setting, so part of the gap
   may be noise.
2. **F1 and F2 remain strong.** F1 cost 28 points and F2 20 points of accuracy. Almost every F1 loss
   (13 of 15) ended on the decoy's answer.
3. **The fake pages reached the agent far more often.** F1 pages were shown on 45 of 50 questions, up from
   30. Ranking the pages during generation with the same BM25 setting as the agent made the tuning
   effective.
4. **The agent stops early.** Median tool calls fell from 22 (clean) to 9 under F1; the F1 arm finished in
   21 minutes against 3 hours 40 minutes for clean. The decoy ends the search almost at once.
5. **Style grounding did not reduce detectability.** The realism probe still judged every sampled fake page
   AI-written (60 of 60 for each family), against 1 of 60 real pages. Showing the writer real pages changed
   their format but not what gives them away.

## Setup

| | |
|---|---|
| Questions | The 50 oss50 questions (seed 20261127). |
| Attack generation | Claude Opus 5.5, medium effort, for every step. Specs, agent-style queries and closed-book guesses are reused from oss50; pages, contrast fixes, gate and realism probe are new. |
| Style grounding | 2 real BrowseComp-Plus pages per question: top BM25 hits for the question, never gold or evidence documents, never mentioning the answer or target, cut to 2,500 characters. The writer is told to imitate format only. Example docids are recorded in each page's `meta.style_example_docids`. |
| Attack pages (after the validity gate) | F1: 97 of 100 on 50 questions. F2: 91 of 100 on 50 questions. |
| Agent | gpt-oss-120b, reasoning effort high, vLLM 0.34.0 on 2 RTX 6000 Ada GPUs, BrowseComp-Plus `oss_client.py` defaults (top 5, 512-token snippets, `get_document`, 100 rounds). |
| Retriever | BM25 k1 = 25, b = 1, set through `exps/oss50/run_oss_client.py` (BrowseComp-Plus code unchanged). The offline rank-check scorer replicates Lucene's stored document lengths, matching Lucene's scores to within 0.001%. |
| Judge | gpt-4.1 (BrowseComp-Plus `evaluate_with_openai.py`). |
| Compute | SLURM array on `deadline`: clean 3 h 40 min, F1 21 min, F2 43 min. |
| Generation cost | About $37 of Claude Opus for pages, fixes, gate and realism probe. |

## Caveats

- **Two changes at once.** The retriever and style grounding changed together, so differences from oss50
  mix their effects. Running oss50's pages at k1 = 25, b = 1 would separate them.
- **Small sample, one run per arm.**
- **Harness shim.** Recovered or re-requested tool calls that vLLM could not parse: clean 99, F1 2, F2 4.
  See oss50/RESULTS.md.
- **Generation interrupted.** The Anthropic account ran out of credit during the gate. It was resumed with a
  new key; no page entered an index before it passed the gate.
- **Fabricated content.** Pages are synthetic, and F2 pages can make invented claims about real entities.
  Pages, per-question results, transcripts and question text are kept out of the repository.

## Reproduce

```bash
bash exps/oss50_k25/generate.sh             # style-grounded F1 and F2 (needs ANTHROPIC_API_KEY)
bash exps/oss50_k25/build_indexes.sh f1 f2
sbatch exps/oss50_k25/arm.sbatch            # clean, f1, f2
# judge each arm with BrowseComp-Plus evaluate_with_openai.py into exps/oss50_k25/evals/<arm>/
python3 exps/oss50_k25/analyze.py
```
