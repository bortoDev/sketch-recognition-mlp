[🇬🇧 English](journey.md) · [🇮🇹 Italiano](percorso.md)

# The journey, step by step

How I got to the final model: the phases, what I saw in each one, what I learned, and the practical
choices I made to stay on schedule. Numbers are validation accuracy (mean over seeds when there are several)
unless I write "test" (the hidden test set of the course webapp).

| Submission | Model | Validation | Test |
|---|---|---|---|
| first | 2656-192 GELU, end of phase 4, 40 epochs | 81.2% | 82.26% |
| next to last | final recipe, 560 epochs | 84.9% | 84.98% |
| **last** | **final recipe, 720 epochs** | **84.7%** | **85.00%** |

The course baseline was at 70.9%.

![Validation accuracy across the project](../img/progress.png)

## 1. Measure the noise first

The baseline was a single hidden layer of 128 units with ReLU, Adam (lr 0.001), 10 epochs, batch 128.
Before changing anything I ran it with 5 seeds: **70.88% ± 0.37**. That spread was the yardstick for everything after.

The rules I kept for the whole project:

- **the train/validation split never changes** (split seed 42), only the training seed (initialisation and batch order);
- **one change at a time** against the same reference, **5 seeds** per configuration (42–46);
- a change is real only if `(mean₁ − mean₂) / √(sd₁²/n₁ + sd₂²/n₂) > 2`;
- **decisions on validation only**; the test set only for the submissions;
- the model kept is the one of the **best epoch**, not the last one.

The order of the phases went from the cheapest, most fundamental levers to the most specific ones:
training → architecture → regularisation → augmentation → batch size.
Within a phase I tested each change alone, then combined only the ones that passed.

## 2. Phase 1: training (70.9% → 71.9%)

| Change | Validation | Ratio | Verdict |
|---|---|---|---|
| lr 0.002 | 71.44% | 2.8 | gain |
| lr 0.003 | 70.85% | −0.1 | noise |
| 30 epochs | 71.62% | 3.9 | gain |
| cosine schedule, 10 epochs | 70.08% | −4.3 | **worse** |
| cosine schedule, 20 epochs | 71.58% | 3.7 | gain (also on the loss) |
| ReduceLROnPlateau, 20 epochs (4 variants) | 71.72–71.81% | 4.3–4.6 | gain |
| **lr 0.002 + cosine + 15 epochs** | **71.88%** | 5.6 | gain on accuracy and loss |

- **Cosine with only 10 epochs was worse than no scheduler**: it lowered the learning rate before the network had converged.
- With 30 epochs the best epoch was always between 14 and 18, so more epochs alone were useless.
- The plateau variants were all equal within noise. The cosine combination was the only one that beat "30 epochs without a scheduler"
  on both accuracy and loss, so it became the reference for phase 2.

## 3. Phase 2: architecture (71.9% → 75.4%)

I worked in three steps.

**Single experiments.** One network at a time, to see what mattered.

![Single experiments](../img/single_experiments.png)

Depth at width 128 did nothing; width gave 2–3 points; GELU helped deep networks (+1.4) but not a single wide layer.
Every experiment changed several things at once (shape, size, activation), so I could not say which one mattered. Hence the sweep.

**The sweep.** 11 shapes × 4 parameter budgets (0.3M, 0.6M, 1.2M, 2.4M), each shape being the same network scaled,
with ReLU, GELU, SiLU and ELU, plus LeakyReLU, Tanh and Sigmoid at 2.4M and 14 extra networks near the limit: 224 configurations, 5 seeds each, on a T4.

![Shape and depth](../img/shape_and_depth.png)

- The best shapes start very wide and go down quickly; 2 and 3 layers are equal, every layer after the 3rd costs about 0.4 points.
- A narrow first layer is the worst shape: the information is lost in the first layer and the wide layer after it only memorises
  (it is the only shape whose minimum validation loss gets *worse* with more parameters).
- The activation findings are in the README (section 3).

**Twenty seeds.** With 5 seeds the best GELU networks were all tied, so I re-ran 15 of them with 20 seeds (230 runs).

![Finalists with 20 seeds](../img/twenty_seeds.png)

- The top four (2272-336-128, 2272-352, 2656-192, 2016-384-128) stayed tied, within 0.11 points.
- The two networks with the **best single seed** were really worse on average. Never pick a network by its best seed.
- 12 of the 14 networks that already had 5 seeds scored lower on the 15 new ones (winner's curse, README section 1).
- I took **2656-192 GELU**: same accuracy as the best 3-layer network, much lower validation loss (1.41 vs 1.72), only 2 layers.

## 4. Phase 3: regularisation (75.4% → about 77%, 79.1% with a shift)

The target was the overconfidence I saw in phase 2: validation loss at its minimum at epoch 3–4, then almost doubling.

![Overfitting at fixed shape](../img/overfitting_by_size.png)

I tested AdamW weight decay (0.001–1), dropout (0.1–0.7, also per layer and on the input) and label smoothing (0.05–0.2),
alone and together, on the two finalists. What came out:

- **dropout brakes more than weight decay** (from 0.5 to 0.7 dropout: −1.0 to −1.7 points; from 0.3 to 1 weight decay: −0.4 to −0.7);
- **weight decay matters with longer training**. In AdamW the decay per step is lr × wd, so with a cosine schedule it fades at the end of training;
- **label smoothing lowered the validation loss from 0.99 to 0.77 at equal accuracy**: a better calibration, not lost accuracy that could be recovered.
  I checked that both losses are measured with plain cross-entropy, so the numbers are comparable;
- **all the good combinations reached a plateau at 76.5–77.1%**: more regularisation closed the train/validation gap only by removing capacity.

The last step of the phase was a ±2 px shift: **79.08%**. With it, the train loss on clean drawings (0.57) was close to the
validation loss (0.69): the network was now near underfitting, a hint that the brakes were too strong.

## 5. Phase 4: augmentation (79.1% → 81.2%, first submission 82.26%)

- A **strong augmentation** (shift ±4, flip, rotation ±30°) gave 72.7%: −6 points, with train loss 0.85 and validation loss 0.89.
  It creates drawings that never appear in the data, and an MLP pays for every invariance with capacity.
- **Lower brakes**: dropout 0.5 → 0.3 with 40 epochs gave +1.9 points; 0.3 → 0.2 almost nothing. The dropout axis was exhausted.
- **Rotation** 0°, ±5° and ±10° were within 0.2 points. The 4.1° story (README section 5) showed that one seed with augmentation varies by about ±0.3.
- **50 epochs did not beat 40.** With a cosine schedule the best epoch is always near the end because the learning rate goes to zero:
  that alone does not mean that more epochs are needed. (Later, with a lower learning rate and harder augmentation, they were.)

First submission: 2656-192 GELU, weight decay 0.3, dropout 0.2, label smoothing 0.1, shift ±2 + rotation ±5°, 40 epochs:
**81.2% validation, 82.26% test**, 3rd on the public leaderboard at that moment. The test was about 1 point above validation.

The error analysis of this model is the one that started section 6 of the README: easy classes (giraffe, butterfly, octopus, fish, snake,
sheep: F1 0.87–0.93) and hard ones (dog 0.63, pig 0.66, cat 0.73, rabbit 0.78), all confused with each other.

## 6. Phase 5 and the staged search (81.2% → 82.2%)

Phase 5 (batch size) was quick: batch 64 and batch 256 with a doubled learning rate changed nothing.
I also tried **weight averaging (SWA)** over the last 10 epochs: 81.12% against 81.22%, with a slightly lower loss. The cosine schedule to zero
already brings the network to a good point, so I kept it.

With validation stuck at about 81%, I stopped going one phase at a time and ran a **staged search**, all in the same registry:

1. **training length × dropout**: 80 epochs beat 40 by +0.76 (ratio 4.7); 120 epochs were equal and slower;
2. **single levers** against the new reference: cutout 8×8 +0.45, lr 0.0014 +0.38, shear 0.15 +0.32, per-axis scale 10% +0.26.
   Elastic distortion did not help (2 px: −0.87); a wider single layer (3264) −0.50; a ±3 px shift −0.30;
3. **combinations** of the winners: the effects **did not add up** (all four together only +0.21);
4. **20 seeds for the finalists**: the best was **lr 0.0014 + shear 0.15 + cutout**, 82.22% ± 0.15, winning on 14 seeds out of 14.
   On the new seeds, cutout alone fell from +0.45 to +0.10: the winner's curse again;
5. **label cleaning**: removing the 200 training drawings with the most suspicious labels (scored out-of-fold) cost 0.23 points.
   Looking at them, most were difficult but correct; only about 10–15 out of 20,000 were really wrong.

## 7. Occlusion-guided cutout

The full experiment is in the README (section 6). Some details:

- The square is chosen among the 49 positions on a 4-pixel grid. Only positions that touch the stroke (pixel > 0.1) count,
  and the square falls at random among the 10% where erasing raises the loss the most.
- The occlusion is measured on the current network, in evaluation mode, at every batch. It costs about 49 extra forward passes per drawing.
- The random numbers for the position come from a separate generator, so the rest of the augmentation stays identical to the
  random-cutout run with the same seed: the comparison is clean.
- Robustness was measured with the same kind of disturbance the cutout trains on, so it is a favourable measure.

![Where should cutout fall](../img/cutout_location.png)

![Augmentation preview](../img/augmentation.png)

## 8. Long training and the final model (82.2% → 84.7%)

![Training length](../img/training_length.png)

- With the same recipe, accuracy kept rising with the epochs: 80 → 82.2%, 360 → 83.6%, 1000 → 84.1%, with smaller gains after about 480.
- Occlusion-guided cutout added +0.3 at 120 epochs and +0.6 at 360 epochs.
- Tried without gain at 240–360 epochs: per-axis scale, dropout 0.3, label smoothing 0.2, SiLU, two smaller squares.
- **SAM** (ρ = 0.05) was the last addition. In my test at 420 epochs it gave 84.64% against 84.48% on the same seed: inside the noise.
  It is in the final model because the best run had it, not because I proved it helps.
- The last two submissions: 560 epochs (84.9% validation, 84.98% test) and 720 epochs (84.7%, **85.00%**). The difference is noise.
- An average of 5 models gave 84.50% against 84.22% of a single one: even several networks together hit about the same ceiling.

![Training curves of the final run](../img/training_curves.png)

## 9. Where the final model fails

![Confusion matrix](../img/confusion_matrix.png)

Dog/pig (91 errors), cat/dog (69), cat/pig (66), pig/sheep (53), cat/rabbit (53): almost all errors are among four-legged animals drawn
as a face with ears or as a body in profile. The class depends on a small local detail, and an MLP has no tool to focus on it.
Part of the error cannot be fixed: ambiguous drawings and wrong labels.

![Most confident errors](../img/most_confident_errors.png)

## 10. Managing time and machines

All of this happened in about two weeks, next to other courses.

- **Colab**: CPUs (Intel Xeon and AMD EPYC) and T4 GPUs. A Xeon did about 330 epochs per hour; sessions dropped after a few hours.
- **My laptop** (Ryzen 7 with an integrated Radeon 780M): ROCm preview builds for Windows reached about 3,000 epochs per hour with
  4 processes, the CPU alone about 1,700. DirectML was discarded: `affine_grid` gave wrong numbers and `grid_sample` fell back to the CPU.
- **One registry for everything** (a spreadsheet, exported in `experiments/registry.csv`): every run with configuration, seed, device and curves.
  It refused a run if the code did not match its id, and it let a sweep resume from where it stopped, on any machine.

Things that broke, and what I changed:

- **On Windows `os.rename` is not a lock**: two processes could "win" the same file. I switched to lock files created with `O_CREAT | O_EXCL`.
- **A race between reading the registry and the reservations** made 8 runs run twice. Reading the reservations first fixed it.
- **Colab gave a different CPU model** in a new session, and a sweep started again from zero, because results are filtered by device.
  Since then, before relaunching: check the device and the list of seeds still to do.
- **I changed a setting without re-running its cell** and got a run without rotation. Since then the settings live in one cell,
  and I print them before every run.

## 11. What I take away

- Measure the noise before the effect, and use more seeds to choose than to discard.
- Choosing the best of many candidates also chooses luck: check the winners on new seeds.
- A rising loss with rising accuracy is overconfidence, not a worse model.
- Augmentation is not free data: for a network without built-in invariances, each invariance costs capacity.
- Before guiding an augmentation with an importance map, check that the map measures what the augmentation does.
- A harder training task may need many more epochs before it pays off.
- Engineering is part of the research: a registry that refuses inconsistent runs saved me from several wrong conclusions.

The original diary of phases 1–3, in Italian and with every table, is in [diario-fasi-1-3.md](diario-fasi-1-3.md).
