# RotLoop

**Why did 18 separately trained transformers all fail on the same 122 sequences?**

I trained 20 small looped transformers to track the order of five cards. Each model saw at most eight moves during training. I wanted to know whether rotating the hidden state between loops would help the models track longer sequences.

At 32 loops, the capped rotation models were more accurate than the baseline on eight moves. On 32 moves, both fell to near chance. So I split longer sequences into short blocks and passed the model’s predicted card order from one block to the next.

That exposed a shared error. **18 models scored above 95% on the short task. On 122 of 672 longer sequences, every one of those models got at least one step wrong.** I could identify those 122 sequences exactly by checking for a block that began with the same non-neutral move twice.

I discovered this pattern after reviewing the errors. On **one model and 512 new sequences**, I tried putting a neutral move, which leaves all five cards in place, before the repeated pair. The number of fully correct sequences rose from **370 to 509** with the same weights and number of model calls.

[Shared-error study](RotLoop_Carry_Audit.pdf) · [Rotation and depth experiments](RotLoop_Report.pdf) · [Methods and data](METHODS.md)

## The puzzle

Imagine starting with five cards in order. One allowed move cycles the first three cards. Apply that same move twice.

| Step | Card order |
|---|---|
| Start | A B C D E |
| After one move | B C A D E |
| After two identical moves | C A B D E |

The model must predict the order **after every move**. Each move and answer is encoded as one of the 60 even permutations of five objects, the group A5. A random final guess succeeds about 1.67% of the time.

## More loops versus more moves

One loop is a pass through the same two transformer layers. Between loops, the baseline scales each internal coordinate separately. The rotation model also turns pairs of coordinates by a learned angle capped at 22.5° per loop.

![Final-answer accuracy for seven training seeds per configuration. With eight moves the capped model retains more accuracy as loops increase. With longer inputs both lines approach chance.](figures/depth-and-length.png)

Each line averages seven training runs. At **32 loops**, the capped configuration averaged **68.51%** on eight moves versus **31.53%** for the baseline. With 32 moves and the same loop count, those scores fell to **1.94%** and **1.80%**. The two panels use separate evaluation sets. The configurations also differ in how they scale the state, so this comparison cannot isolate rotation alone.

## Why 18 models shared a mistake

I split long sequences into short blocks and passed each predicted answer into the next block. On 128 moves, the capped models got every step right 70.57% of the time, compared with 70.70% for the grouped baseline without rotation on the same three training seeds.

For each sequence, I checked where the models first went wrong. In the first block, I compared the first two moves. In later blocks, I compared the correct answer from the previous block with the next move. The model itself only received its own prediction.

Across the 18 models and 122 shared failures, the first error landed on the second copy of a repeated move in **[2,191 of 2,196 cases](outputs/first_error.csv)**. In every one of those 2,191 cases, the model copied the move instead of updating the card order. Individual models also missed other sequences.

Think back to the card example. The two moves look identical, yet their answers must differ. At the start of a block, this attention mechanism sees identical values at both positions. Giving those values different weights still produces the same average.

## Can a neutral move help?

The pilot used **one model** and 512 new sequences of 128 moves. Each method used the same number of calls and had one spare slot for a neutral move. A sequence counted as correct only if every intermediate answer was right.

| Placement of the neutral move | Fully correct sequences |
|---|---:|
| At the end of each block | 370 / 512 (72.27%) |
| At the beginning of each block | 503 / 512 (98.24%) |
| At the beginning only for a repeated non-neutral start | 509 / 512 (99.41%) |

The conditional rule fixed 139 sequences compared with putting the neutral move last. It beat always putting the neutral move first by just six sequences. Whether that advantage holds across other models remains open. This study covers a synthetic puzzle. It makes no claim about general language reasoning.

## Check the results

With Python 3.10+ in the repository root, rebuild the tables from the included data on CPU.

```bash
python -m pip install -r requirements.txt
python analyze.py
python audit_carry.py
```

Start with [accuracy by model](outputs/depth_means.csv), [shared errors](outputs/shared_misses.csv) or [the neutral-move test](outputs/padding_control.csv). The [methods](METHODS.md) cover all 20 runs, related work, and the limits of the evidence. Model weights are excluded. Repeating inference requires the original checkpoints.
