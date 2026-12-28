# RotLoop methods and evidence

[Research overview](README.md) · [Depth and attention report](RotLoop_Report.pdf) · [Carry audit](RotLoop_Carry_Audit.pdf)

## Experimental design

The task is the A5 prefix product. At position i the target is the ordered product of the first i permutations. The starting order is the identity, token 0. Each input is a uniformly sampled group element. All models have a causal two-layer core, width 256, four attention heads and about 1.67 million parameters. The same weights are reused across loops. Training used eight loops, a length curriculum from four to eight tokens, batch size 64, and 120,000 updates per run. Total logged training time across 20 runs was 49.71 hours.

| Run family | What happens to the state between loops | Seeds |
|---|---|---|
| `diag` | Separate decay per coordinate | 1–7 |
| `static_norot` | Two groups share decay rates within each group | 1–3 |
| `static_rot` | Grouped decay plus an uncapped learned rotation in each coordinate pair | 1–3 |
| `rot_cap_pi8` | Grouped decay plus rotation bounded at π/8 per loop, with a lower initial frequency range | 1–7 |

All families use rotary position information inside attention. The rotation under study acts separately on the recurrent state. The rotation angles in the measured runs are learned during training and fixed during inference. Input-dependent variants in the source were outside the measured sweep.

Final accuracy scores the last product only. Exact accuracy requires every product in a sequence to be correct. Mean position accuracy gives partial credit. L counts input tokens and T counts loops. Seeds identify separate training runs. Evaluation sets are shared within each probe.

## Depth and attention results

Input length L counts tokens. Depth T counts recurrent applications of a two-layer shared core. The model learns to compose a sequence of even permutations of five objects, predicting the product so far at each position. There are 60 possible answers. Uniform chance at the last position is 1.67%.

| Configuration | Seeds | L8 T8 | L8 T32 | L8 T128 | L32 T32 | L32 combined attention | L32 block composition |
|---|---:|---:|---:|---:|---:|---:|---:|
| Diagonal | 7 | 85.94% | 31.53% | 5.02% | 1.80% | 2.62% | 85.76% |
| Grouped, no rotation | 3 | 99.97% | 49.77% | 35.74% | 1.69% | 24.22% | 99.90% |
| Uncapped rotation | 3 | 66.99% | 30.34% | 11.59% | 1.30% | 46.88% | 66.86% |
| Capped rotation | 7 | 99.96% | 68.51% | 54.24% | 1.94% | 50.67% | 99.94% |

Cells show mean final-answer accuracy with all runs retained. The L8 columns use the original evaluation log. L32 T32 and block composition use the 1,024-example depth probe. Combined attention uses 256 other examples. Compare the combined result with its own matched baseline of 1.79% for capped models. The three-seed families use seeds 1–3. The seven-seed families use seeds 1–7.

- **Depth.** With eight tokens, the 32-loop capped-minus-diagonal difference was +32.88 percentage points on seeds 1–3 and +40.06 points on seeds 4–7. The first screen for uncapped rotation at T16 failed. The revised bounded screen on seeds 1–3 passed the documented 58.5% mean and 60,000-step loss criteria. T32 was chosen after inspection of earlier curves. These are descriptive comparisons.
- **Longer inputs.** On the ordinary depth grid, no checkpoint exceeded 2.73% at position 32 for any of the first 32 loops. Four predicted eight-token products fed through the model again gave 7,164 correct finals in 7,168 capped evaluations. This supplies an associative decomposition. It scores only the final product. Grouped models without rotation also performed well.
- **Attention.** Use the current token and six predecessors plus token 1. Limit rotary distance to token 1 to seven. Keep the state of one-based position i after loop max(8, i + 2). Adding that last step to the first two increased exact-sequence accuracy in every capped seed, from 21.88% to 45.15% on average. The seven final-answer scores for the full intervention ranged from 2.34% to 98.05%.
- **A useful counterexample.** Capped seed 7 scored 77.73% on eight tokens after 32 loops but only 2.34% on 32 tokens with the full intervention. Capped seed 5 scored 3.71% and 43.36%, respectively. Extra-loop stability alone would have ranked those two checkpoints in the opposite order.

## Carrying predictions across blocks

The first call processes eight tokens. Each subsequent call processes the preceding predicted product and up to seven new tokens. A final short block gets right padding. No true intermediate products are supplied. This uses associativity and a hand-designed schedule. The four-block test above instead combines four predicted products in one final call and scores only the last answer.

### Carry across models

On the larger 128-token set, the seven capped checkpoints averaged 95.98% final accuracy and 70.59% exact sequence accuracy. On matched training seeds 1–3, capped rotation scored 95.96% final and 70.57% exact. Grouped decay without rotation scored 96.61% final and 70.70% exact. These are descriptive comparisons. A small difference with only three paired seeds cannot establish equivalence.

### Shared errors

The shared-error analysis covers the 18 models that exceeded 95% final-answer accuracy at length and depth eight. Diagonal seed 5 and uncapped seed 2 remain in all-family means. For each of the four evaluation sets, the sequences missed by all 18 were precisely those with a repeated non-identity block start along the correct running product. Individual models made a few additional errors. The rule was discovered on the sweep. The four sets are exploratory evidence.

A5 contains 60 possible tokens. Token 0 is the identity. In the first block, compare the first two inputs. In each later block, compare the true incoming product and the first new token for error attribution. Their equality at a non-identity value flags a risk. The model sees its own prediction as the carry. The true incoming product is never used to make a prediction.

For a repeated non-identity start g, g, the correct outputs are g, g². These must differ by group cancellation. In a causal attention layer without a start token or absolute position information in the values, both initial positions have identical values. Each softmax-weighted sum of these values is the same in exact arithmetic, even with rotary queries and keys. Shared per-position operations and loop transitions preserve this equality inductively. The pair cannot both be right. In later blocks the first output is discarded, so the second answer specifically fails when the one-token prediction returns g. This qualification matters. Finite-precision implementations can depart from exact equality.

Under independent uniform inputs, each tested pair along the correct path is equal and non-identity with probability 59/3600. The independent uniform tokens between tests reset the running product distribution. With 19 calls, the expected fraction with no such repeats is (1 − 59/3600)^19, or 73.05%. This figure describes how often an input pattern occurs. Actual accuracy also depends on what the model predicts. The measured fraction on input seed 2365129 was 181/256, or 70.70%. The 32-sequence sample had only three flagged inputs, explaining the unusually high exact score on that set.

### A matched padding pilot

On one selected uncapped seed 3 checkpoint, we tested 512 new 128-token sequences, input seed 4917063. The control uses 22 calls, each of length and depth eight, with room for one neutral symbol. Every condition consumes seven initial tokens followed by groups of up to six additional tokens carried forward with a predicted product. Right padding achieved 370 exact sequences. Always putting the identity first achieved 503. Moving it to the front only for a repeated non-identity start achieved 509. The 139 gains and zero losses in the conditional comparison are paired by sequence. The gain over always-left padding is only six net sequences. The older 19-call sweep is a separate experiment.

[StableMask, Appendix B](https://openreview.net/pdf?id=GFfWzAReAc#page=14) discusses identical-token symmetry with relative positional information and breaking it with a start token. The possible contribution here is quantifying how often blockwise evaluation reintroduces this limitation and checking it against actual first errors. Originality has not been established.

### Earlier single-checkpoint comparison

The NumPy reference uses uncapped seed 3 (3e745c931a). The checkpoint was already known to do well with revised attention. This is a selected model. The examples below are fresh and identical across methods. For the carry baseline, process the first eight tokens, then prepend the last predicted group element to up to seven new tokens. Discard the repeated position in the output. The last block gets causal right padding. No labels are fed back.

| L128, input seed 2365129 | Final correct | Every prefix correct | Mean position accuracy |
|---|---:|---:|---:|
| Original | 2 / 256 | 0 / 256 | 5.41% |
| Combined attention | 143 / 256 | 121 / 256 | 79.43% |
| Carry predicted product | 246 / 256 | 181 / 256 | 99.22% |

Of the 256 sequences, 78 were exact under both revised attention and carry, 103 only under carry, 43 only under revised attention and 32 under neither. The methods can fail on different examples. Carry uses 19 serial calls of eight loops each with short contexts. Direct methods use 128 loops on the full input. Speed and memory were not measured. A fixed multiplication table also solves this synthetic task exactly. The scientific question concerns what the network learned.

The selected reference model is included in the 20-checkpoint carry sweep. Its reference predictions serve as a cross-check and do not count as another training seed.

## Reproducing the analysis

Follow the [two CPU analysis commands](README.md#check-the-results) in order. They regenerate the CSV files under outputs from stored logs, predictions and summaries. The archived attention sweep contains aggregate scores only. The selected checkpoint controls include prediction arrays.

The first script checks the ZIP, joins by run ID, verifies all 20 grids against the depth summary, regenerates permutation targets, checks composition outputs, and validates the 200 attention rows. It regenerates the CSVs in [outputs](outputs). Most accuracy fields are proportions. Columns ending in correct or of_256 are counts. For comparisons across models, the training seed is the unit of replication. All models share evaluation inputs within a probe. The padding pilot compares paired sequences for a single selected checkpoint.

The second analysis checks every row of [the carry sweep](data/carry_sweep.zip) by reconstructing A5 labels independently, composing the five-element permutations directly. All 80 records matched. Its outputs include [all records](outputs/carry_checked.csv), [family averages](outputs/carry_groups.csv), [matched attention comparisons](outputs/matched_carry_attention.csv), [shared errors](outputs/shared_misses.csv), [first errors](outputs/first_error.csv) and [padding control](outputs/padding_control.csv).

To regenerate the README chart separately, install matplotlib and run `python figures/plot.py`. The left panel uses training-log evaluations at fixed L=8. The right uses FP32 probe measurements with T=L. The two models that failed the short task are retained in these averages where applicable.

## Optional inference with original weights

The included CPU analysis requires no trained weights. New inference does. For the two standalone PyTorch sweeps, copy the script to the original project folder with the bounded-angle version of rotloop.py and the 20 checkpoint files under ckpts. Install PyTorch separately for the intended device. Run `python rotloop_carry.py` to repeat the archived carry sweep. Use the next command to replicate the padding pilot across checkpoints.

The optional script checks the run IDs and performs a matched right, conditional and always-left comparison with fixed inputs. The output is a new timestamped padding ZIP containing 60 summary rows and prediction arrays. No weights are changed. The multi-checkpoint GPU replication is pending. The padding code was tested against an exact group evaluator, and its shared NumPy logic was run on one real checkpoint.

```powershell
python .\rotloop_padding.py
```

The primary comparison is conditional minus right padding on the fraction of completely correct sequences. Report all seeds, keep the 18 previously successful models as a separate descriptive subset, show always-left results, and separate the original reference checkpoint from the 19 others. A failure to consistently improve over always-left padding would favor that simpler rule.

To repeat just the padding pilot on CPU, use `python padding_control.py ckpts/3e745c931a.pt` in a working copy of this repository. This regenerates the stored padding predictions.

### Earlier CPU controls

Weights are intentionally omitted from this repository. For optional inference, put the original 3e745c931a.pt under ckpts. The reference loader checks its SHA-256 and reads fixed tensor buffers. Run the following in a working copy because the scripts regenerate the stored extra prediction arrays. No optimizer runs.

```powershell
python .\attention_check.py .\ckpts\3e745c931a.pt
python .\carry_check.py .\ckpts\3e745c931a.pt
python .\carry_holdout.py .\ckpts\3e745c931a.pt
python .\direct_holdout.py .\ckpts\3e745c931a.pt
python .\analyze.py
```

The fresh 32-token input seed is 1620287. The extra controls include window alone and distance alone, which are absent from the 20-checkpoint sweep. The earlier NumPy pilot uses the same input seeds as the PyTorch sweep and is excluded from every aggregate. On that checkpoint the two backends agree on the final and exact counts in all ten comparisons. One 64-token baseline position differed in aggregate.

## Files and provenance

- [Original ZIP](data/RotLoop_Final_Results.zip) contains the full experiment log and the depth results. The separate depth summary was identical byte for byte and was counted once. The earlier 9- and 14-record logs were subsets of these 20 runs. Seed 0 calibration is outside the analysis.
- [32](data/attention32.csv), [64](data/attention64.csv) and [128](data/attention128.csv) are the original attention summaries renamed by length. Input seeds 950031, 950032 and 950033 used 256, 128 and 32 examples, respectively. Predictions for individual examples were unavailable for this full sweep. Its counts can be checked for consistency but individual outcomes cannot be reconstructed from these summaries.
- [Source](source) includes training, depth probe, attention test and the bounded screen evaluator. Original training and PyTorch probing require PyTorch separately. The two standalone PyTorch sweep scripts in the root run beside the original rotloop.py file.
- [Depth](outputs/depth_means.csv), [paired cohorts](outputs/paired.csv), [all runs](outputs/runs.csv), [attention by condition](outputs/attention_means.csv), [paired changes](outputs/attention_contrasts.csv), [extra controls](outputs/extra_controls.csv) and [fresh L128](outputs/fresh128.csv) provide the tabulated evidence.

## Limits and related work

The capped setup changed the angle constraint and the initialization range. The diagonal comparator also changes grouping and scale. These comparisons cannot isolate the cap. A focused follow-up would pair the same grouped architecture and initialization with and without the cap. 

Blockwise rotation has prior work in [Rotate the Loop](https://arxiv.org/abs/2610.14030). [Depth Is Not Enough](https://arxiv.org/abs/2612.12889) studies test-time attention restriction to operand positions. [StreamingLLM](https://arxiv.org/abs/2309.17453) uses initial tokens with a recent attention window. RotLoop evaluates a combination of interventions on this specific task. The experiment establishes neither architectural novelty nor performance on language modeling.
