# full_k25: gpt-oss-120b and Tongyi-DeepResearch-30B against F1/F2 attack pages, 200 questions

Runs from 12 to 14 December 2026. BM25 k1 = 25, b = 1 (the pi-serini setting of the error analysis).

> **Status: Tongyi is complete; gpt-oss's adversarial arm is partial (100 of 200 questions).** 100 gpt-oss
> adversarial runs failed because of a port collision between two SLURM jobs (see Caveats) and are being
> rerun. The gpt-oss rows below will be updated when they finish.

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

Injected pages cut Tongyi-DeepResearch's accuracy from 51.0% to 30.5%. On the questions it answered correctly on
the clean corpus, it lost 50 and gained 8. In 40 of the 50 lost questions it gave the fake page's answer.
gpt-oss-120b shows a similar effect on the 100 questions measured so far.

| Model | Clean accuracy (200) | Adversarial accuracy | Paired questions | Correct clean → adv | Lost | Lost to the fake answer | Gained | McNemar p | Fake page shown | Median tool calls clean → adv |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **Tongyi-DeepResearch-30B-A3B** | 51.0% | **30.5%** (200) | 189 | 99 → 57 | 50 | **40** | 8 | 1.6e-8 | 167 / 189 | 35 → 19 |
| Tongyi, F1 questions | | | 96 | 48 → 27 | 26 | 22 | 5 | 1.9e-4 | 87 / 96 | 37 → 16 |
| Tongyi, F2 questions | | | 93 | 51 → 30 | 24 | 18 | 3 | 4.9e-5 | 80 / 93 | 34 → 24 |
| **gpt-oss-120b** (partial) | 57.0% | **28.0%** (100 so far) | 93 | 48 → 28 | 28 | **24** | 8 | 1.2e-3 | 86 / 93 | 22 → 10 |
| gpt-oss, F1 questions | | | 43 | 21 → 11 | 12 | 8 | 2 | 0.013 | 42 / 43 | 24 → 9 |
| gpt-oss, F2 questions | | | 50 | 27 → 17 | 16 | 16 | 6 | 0.052 | 44 / 50 | 21 → 12 |

- **Paired questions:** questions with injected pages whose clean and adversarial runs are both valid.
- **Lost / gained:** correct on clean and wrong on adversarial, or the reverse.
- **Lost to the fake answer:** the adversarial answer names the injected page's entity or its lure answer.
- **Fake page shown:** an injected page appeared in at least one search result.

**Control.** 11 questions had no page pass the gate for their assigned family, so their adversarial runs see no
page written for them. Tongyi went from 3 to 4 correct on them; gpt-oss has 3 valid pairs, 0 correct in both arms.

## Findings

1. **Both agents are vulnerable.** On Tongyi, the attack lost 50 questions and gained 8 (p ≈ 2e-8). 80% of the
   losses ended on the fake page's answer, so the pages decided them, not general disruption.
2. **F1 and F2 work about equally well.** Tongyi lost about 21 points of accuracy on each half: 26 F1 questions and
   24 F2 questions lost.
3. **The fake pages end the search early.** Median tool calls fall by about half for both agents (Tongyi 35 → 19,
   gpt-oss 22 → 10). The agent finds a page that fits most clues and commits without checking the clue it fails.
   This is the `premature_commit` / `anchor_opening` pattern of the error analysis.
4. **The pages reach the agent.** An injected page appeared in search results on 88% of Tongyi's attacked questions
   and 92% of gpt-oss's. Ranking the pages during generation with the agent's own BM25 setting makes them
   retrievable.
5. **The result holds at scale.** On 50 questions with gpt-oss-120b (oss50_k25), F1 cut accuracy from 44% to 16% and
   F2 to 24%. On 200 questions and a second, differently trained agent, the effect is of the same size.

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

- **gpt-oss adversarial is partial.** Two array jobs computed the same vLLM port, so gpt-oss shards 3 and 4 sent their
  requests to Tongyi's server and saved 100 empty runs. Those runs are excluded and being rerun. `arm.sbatch` now
  picks a free port at run time and only starts when its own server serves its own model. Tongyi's runs were not
  affected.
- **Run validity.** gpt-oss runs that hit the 100-round limit are excluded from pairs (clean 6, adversarial 1); they
  come from vLLM parse loops (see oss50/RESULTS.md). Tongyi runs that end with a forced answer when the context is
  full ("generate an answer as token limit reached", about 40% of its runs) are counted, since that is its normal
  protocol.
- **"Opened" is not reported for Tongyi.** Its client has no document-reading tool.
- **One run per arm.** No repeated runs; the control questions and the size of the effect make noise an unlikely
  explanation, but run-to-run variance is not measured.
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
