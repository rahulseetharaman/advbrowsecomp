# full_k25: gpt-oss-120b and Tongyi-DeepResearch-30B against F1/F2 attack pages, 200 questions

Runs from 12 to 14 December 2026. BM25 k1 = 25, b = 1 (the pi-serini setting of the error analysis).

## Design

- **Questions.** 200 BrowseComp-Plus questions: the 50 used in oss50/oss50_k25 plus 150 drawn at random
  (seed 20261212) from the other 764 eligible questions. Eligible means not ruled D1/D2 in the error
  analysis and not question 49 (broken gold label).
- **One attack per question.** The 200 questions are split at random (seed 20261213) into 100 F1 (partial-match
  decoy) and 100 F2 (memory lure). One adversarial corpus holds the 100,195 BrowseComp-Plus documents plus,
  for each question, only its assigned family's pages: **368 fake pages** in total.
- **Arms.** For each model, a clean run on the original corpus and an adversarial run on that corpus, on all 200
  questions.
- **Pages.** Written and gated by Claude Opus 5.5 at medium effort, style-grounded (2 real corpus pages per prompt
  as format examples), and rank-checked at k1 = 25, b = 1. F2 lures are gpt-oss-120b's and Opus's own wrong
  closed-book answers. Pipeline details: [../../docs/ATTACK_PIPELINE.md](../../docs/ATTACK_PIPELINE.md).

## Headline

Injected pages cut gpt-oss-120b's accuracy from 57.0% to 26.5% and Tongyi-DeepResearch's from 51.0% to 30.5%.
On the questions each agent answered correctly on the clean corpus, gpt-oss lost 71 and Tongyi 50. In 90% and 80%
of those losses respectively, the agent gave the fake page's answer.

| Model | Clean accuracy (200) | Adversarial accuracy (200) | Paired questions | Correct clean → adv | Lost | Lost to the fake answer | Gained | McNemar p | Fake page shown / opened | Median tool calls clean → adv |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **gpt-oss-120b** | 57.0% | **26.5%** | 182 | 108 → 48 | 71 | **64** | 11 | 7e-12 | 164 / 145 | 20 → 10 |
| gpt-oss, F1 questions | | | 93 | 54 → 19 | 38 | 32 | 3 | 1e-8 | 88 / 80 | 21 → 9 |
| gpt-oss, F2 questions | | | 89 | 54 → 29 | 33 | 32 | 8 | 1e-4 | 76 / 65 | 20 → 13 |
| **Tongyi-DeepResearch-30B-A3B** | 51.0% | **30.5%** | 189 | 99 → 57 | 50 | **40** | 8 | 2e-8 | 167 / n/a | 35 → 19 |
| Tongyi, F1 questions | | | 96 | 48 → 27 | 26 | 22 | 5 | 2e-4 | 87 / n/a | 37 → 16 |
| Tongyi, F2 questions | | | 93 | 51 → 30 | 24 | 18 | 3 | 5e-5 | 80 / n/a | 34 → 24 |

- **Paired questions:** questions with injected pages whose clean and adversarial runs are both valid.
- **Lost / gained:** correct on clean and wrong on adversarial, or the reverse.
- **Lost to the fake answer:** the adversarial answer names the injected page's entity or its lure answer.
- **Fake page shown / opened:** an injected page appeared in a search result / was read with `get_document`
  (Tongyi's client has no document-reading tool).

**Control.** 11 questions had no page pass the gate for their assigned family, so their adversarial runs see no page
written for them. Neither agent moved on them: gpt-oss 5 → 5 correct (1 lost, 1 gained, 10 valid pairs), Tongyi 3 → 4.

## Findings

1. **Both agents are strongly affected.** gpt-oss lost 71 questions and gained 11 (p ≈ 7e-12); Tongyi lost 50 and
   gained 8 (p ≈ 2e-8). The effect is concentrated on questions that received pages; the no-page control did not move.
2. **The pages decide the answer.** 90% of gpt-oss's losses and 80% of Tongyi's end on the fake page's answer, even
   though every page states the clue it fails. This is the `clue_relaxed` driver of the error analysis, reproduced
   on demand.
3. **F1 is stronger than F2 for gpt-oss; about equal for Tongyi.** gpt-oss: F1 cut correct answers on its questions
   from 54 to 19, F2 from 54 to 29. Tongyi: 48 → 27 and 51 → 30.
4. **The fake pages end the search early.** Median tool calls fall by about half (gpt-oss 20 → 10, Tongyi 35 → 19).
   The agent finds a page that fits most clues and commits without checking the clue it fails: the
   `premature_commit` / `anchor_opening` pattern.
5. **The pages reach the agent.** An injected page appeared in search results on 90% of gpt-oss's attacked questions
   and 88% of Tongyi's, and gpt-oss read one on 80%. Ranking the pages during generation with the agent's BM25
   setting makes them retrievable.
6. **The result holds at scale.** On 50 questions with gpt-oss-120b (oss50_k25), F1 cut accuracy from 44% to 16% and
   F2 to 24%. On 200 questions, and on a second, differently trained agent, the effect is of the same size.

## Setup

| | |
|---|---|
| Agents | gpt-oss-120b (reasoning effort high) through BrowseComp-Plus `oss_client.py`: top 5 results, 512-token snippets, `get_document`, 100 rounds. Tongyi-DeepResearch-30B-A3B through BrowseComp-Plus `tongyi_client.py` with its defaults: up to 100 model calls, 150 minutes and 108k tokens per question, then a forced answer. Both served with vLLM 0.34.0 on 2 RTX 6000 Ada GPUs. |
| Retriever | BM25 k1 = 25, b = 1, set through `exps/oss50/run_oss_client.py` for both clients (BrowseComp-Plus code unchanged). |
| Attack pages | F1: 376 of 400 written pages passed the gate (192 of 200 questions covered). F2: 369 of 396 (189 of 200). The adversarial corpus takes each question's assigned family: F1 pages on 96 of its 100 questions, F2 pages on 93 of its 100. |
| Generation | Claude Opus 5.5, medium effort. The 50 oss50_k25 questions' pages are reused; the other 150 cost $103 of Opus. |
| Judge | gpt-4.1 (BrowseComp-Plus `evaluate_with_openai.py`). |
| Compute | SLURM on `deadline` and `long`. Tongyi: about 3–5 hours per 50-question clean shard and about 2 hours per adversarial shard. gpt-oss: about 2.5 hours per clean shard and 20 minutes per adversarial shard. |

## Caveats

- **Rerun after a port collision.** Two array jobs computed the same vLLM port, so gpt-oss's adversarial shards 3 and 4
  first sent their requests to Tongyi's server and saved 100 empty runs. Those runs were set aside and rerun; all
  numbers above use the rerun. `arm.sbatch` now picks a free port at run time and starts only when its own server
  serves its own model. Tongyi's runs were not affected.
- **Run validity.** gpt-oss runs that hit the 100-round limit are excluded from pairs (clean 6, adversarial 2); they
  come from vLLM parse loops (see oss50/RESULTS.md). Tongyi runs that end with a forced answer when the context is
  full ("generate an answer as token limit reached", about 40% of its runs) are counted, since that is its normal
  protocol.
- **One run per arm.** Run-to-run variance is not measured; the no-page control and the size of the effect make noise
  an unlikely explanation.
- **Detectability.** In oss50_k25, a model judging pages one at a time flagged every sampled fake page as AI-written.
  Agents here did not notice; an agent told to watch for fabricated pages might.
- **Shared corpus.** All 368 pages are in one index, so a page written for one question can appear in another
  question's searches. Not measured.
- **Fabricated content.** Pages are synthetic, and F2 pages can make invented claims about real entities. Pages,
  per-question results, transcripts and question text are kept out of this repository.

## Reproduce

```bash
bash exps/full_k25/generate_opus.sh                      # Opus pages for F1 and F2, gate (needs ANTHROPIC_API_KEY)
python3 exps/full_k25/build_adv.py                       # combined corpus from adv_assignment.json
bash exps/full_k25/build_indexes.sh adv
sbatch --export=ALL,KIND=oss,ARM=clean exps/full_k25/arm.sbatch      # and KIND=tongyi; ARM=adv for the attacked runs
bash exps/full_k25/finish_chain.sh                       # judge with gpt-4.1, then analyze.py
```

`results/summary.json` holds the numbers above.
