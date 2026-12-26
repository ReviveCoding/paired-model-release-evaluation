# Paired model release evaluation

Should an update ship if its overall score improves but it loses capabilities the incumbent already had? On 200 BFCL multi-turn tasks, switching GPT-5.2 from native function calling to prompt-based calling raised passes from 67 to 94. On the 100 missing-function and missing-parameter tasks, passes rose from 30 to 42. Seven of the 30 previous successes regressed. Retaining 23/30 fell below the registered 80% threshold, so the update was rejected.

## Reproduce on CPU

Use Python 3.12. From this directory run

```sh
python -m pip install -r requirements.txt
python reproduce.py example
python reproduce.py audit
python -m unittest discover -s tests -v
```

The audit replays the recorded sequence of batch requests against paired grades. Before each request it checks that the decision was open. At termination it checks the decision against a separately computed exhaustive census and verifies submitted slots and newly observed scores. A slot is one position in a submitted batch, including a cached example that accompanied another item.

## Results and scope

| Evaluation | Observed result |
|---|---|
| Public paired evaluations | 33 model or configuration changes from 18 lineages on BFCL and IFEval. Of 20 changes with higher overall pass counts, 15 failed the release contract. |
| Decision correctness | All 1,254 archived policy runs matched their census. Of these, 1,242 ended before all missing scores were observed. The runs reused the same 33 changes. |
| Measured development GPU | On 32 IF-RLVR training prompts, SmolLM-135M-Instruct versus SmolLM2-135M-Instruct, BF16 batch 4, the combined policy took 384.51 seconds versus 663.41 for fixed random order over two rounds, saving 42.04%. Cache preparation and exhaustive scoring were accounted separately. |
| Strong simple baseline | In a separate standardized crossover on the same panel, floor-first took 170.28 seconds and the learned policy took 169.48. Both needed 12 response slots per round. |
| Later learned policy | On the 32 eligible historical changes the matched 16-rollout baseline needed 3,916 slots versus 4,212 for the candidate. Its resource gate was missed. |

The contract requires each registered group to stay within five percentage points of the incumbent and to pass at least 20% of its items. Critical items must retain at least 80% of incumbent successes. BFCL uses four groups and combines both missing-information groups for retention. IFEval checks the complete panel and the multiple-instruction group, using the latter for retention.

The independent 12-lineage, 300-prompt IFBench GPU study is on hold at 0/12. This release reproduces the archived decisions and summarizes completed hardware measurements. GPU timing applies to one development model pair. CI requires neither a GPU nor model downloads.

## Evidence

The two compressed JSON files contain item IDs, groups, grades and policy actions. In each trace the permutation identifies the physical item order, the cache lists known incumbent positions, and each action encodes twice the batch index plus the arm (0 incumbent, 1 candidate). The measured GPU files contain recorded two-round results. The studied checkpoint weights and the original prompts are available from their respective publishers.

Public grade sources include the [BFCL results snapshot](https://github.com/HuanzhiMao/BFCL-Result/tree/cadd76a8dc62984e7bf15ecaf358f070bae745cc/2025-12-16) and the [Open LLM Leaderboard model-detail datasets](https://huggingface.co/open-llm-leaderboard). Instruction checks follow [Google Research IFEval](https://github.com/google-research/google-research/tree/448da0198aafe6b14acac070a170fcc31a61767c/instruction_following_eval). The compact release was derived from evidence archive SHA-256 `f0abeac0ef24fa70da546011be5c7394b53f332fe5100e0ff513f3e3ee091283`.

## Technical report

[PDF, 10 pages](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)
