<p align="center">
  🇬🇧 <b>English</b> · 🇮🇹 <a href="README.it.md">Italiano</a>
</p>

# Sketch recognition with a plain MLP

A model that recognises the animal in a hand-drawn 28×28 sketch (Quick, Draw!, 10 animals), using only fully connected layers.
I built it as a university assignment for a Machine Learning course (2026). The model was scored on a hidden test set.

| | Validation accuracy | Test accuracy |
|---|---|---|
| Starting baseline (128 ReLU, 10 epochs) | 70.9% | – |
| First submission (end of the phases) | 81.2% | 82.26% |
| **Final model** | **84.7%** | **85.00%** (5th on the public leaderboard; 1st: 86.02%) |

## The constraints

The model had to be a plain multilayer perceptron:

- **only `nn.Sequential` with `nn.Linear` layers**, a standard activation after each hidden layer (default options) and optional dropout.
  No convolutions, no BatchNorm, no custom modules;
- **at most 2,600,000 parameters** and a **10 MiB** exported file;
- input: the 784 pixels divided by 255; output: 10 logits;
- a limited number of submissions to the hidden test set.

Without convolutions the network sees a drawing as 784 unrelated numbers. Everything a CNN gets for free (a shifted cat is
still a cat, a detail is a local group of pixels), an MLP has to learn, and pay for with parameters.
Most of what follows comes from this.

![Sample drawings](img/samples.png)

## 1. Measure the noise before the effect

Two runs of the same configuration with different seeds differed by 0.3–0.4 points, and many changes I wanted to test
were smaller than that. So before changing anything I ran the baseline with 5 seeds and fixed a rule:
**one change at a time, 5 seeds per configuration, and a real effect only if the difference is more than twice its
standard error** (`(mean₁ − mean₂) / √(sd₁²/n₁ + sd₂²/n₂) > 2`). Five seeds to discard a change, twenty to choose between finalists.

What I learned:

- **With 5 seeds the rule sees about 0.44 points; with 20 seeds about 0.22.** Half of the "improvements" I saw with one seed disappeared with five.
- **The winner's curse is real.** I picked 14 finalists because they were at the top with seeds 42–46. On 15 new seeds,
  12 of them scored lower: choosing the best of many candidates on the same seeds also chooses some luck.
  Later it happened again: cutout alone looked like +0.45 points and was +0.10 on new seeds.
- **The hardware changes the numbers.** With the same configuration and seeds, an AMD CPU gave +0.33 points on average over an
  Intel Xeon, and a T4 GPU −0.22: as large as the effects I was measuring. So every comparison pairs the same seed *and* the same device.

![Winner's curse](img/winners_curse.png)

## 2. The loss went up while the accuracy went up

In the architecture phase the validation loss reached its minimum at epoch 3–4 and then almost doubled, while the
validation accuracy kept rising until epoch 10–15. My first reading was "overfitting, the model gets worse", but the accuracy said the opposite.

![Overconfidence and its fix](img/overconfidence.png)

- Without regularisation the train loss goes to about 0 and the validation loss climbs from 0.85 to 1.49, while accuracy still rises to 75.2%.
- With weight decay, dropout and label smoothing the validation loss stays flat at 0.75 and accuracy reaches 76.8%.
- **Label smoothing alone lowered the validation loss from 0.99 to 0.77 without changing the accuracy.**
- At equal accuracy, 2-layer networks had a much lower validation loss than 3-layer ones (1.41 vs 1.72).

The network was becoming **overconfident**: its wrong answers became more and more certain, so the loss grew, while its ranking of the
classes kept improving, so the accuracy grew. Part of the loss gap was calibration, not lost accuracy.
From here on I decided on accuracy (the leaderboard metric) and used the loss as a warning signal.

## 3. How activation functions behave

A sweep of **11 network shapes × 4 parameter budgets (0.3M–2.4M) × 4 activations**, 5 seeds each, plus LeakyReLU, Tanh and
Sigmoid at 2.4M: 224 configurations.

![Activation functions by parameter budget](img/activations_by_budget.png)

- **GELU gains the most from extra parameters**: +0.55 points per doubling, against about +0.4 for ReLU and SiLU and +0.09 for ELU.
- **SiLU is better on small networks**: at 0.3M it beats GELU on 10 shapes out of 11 (paired t-test, p = 0.025). From 1.2M GELU is ahead.
- **In a deep, narrow network (8 equal layers) the ranking changes**: ELU is the best up to 1.2M, ReLU is about 2 points behind,
  and Sigmoid does not learn at all (10%, chance level).

Without normalisation, the way the signal passes through many layers matters. ReLU outputs 0 for every negative input, so some
neurons can stop learning; ELU keeps the activations closer to zero on average; the sigmoid derivative is at most 0.25, and after
8 layers the gradient is multiplied by at most 0.25⁸ ≈ 0.00002. Why SiLU wins on small networks is still only an observation:
I have no sure explanation.

## 4. Width beats depth

| Hidden layers (first layer 2656, ~2.6M parameters, GELU) | Validation accuracy |
|---|---|
| 2 (2656-192) | 75.36% |
| 3 | 75.32% |
| 4 | 74.88% |
| 5 | 74.52% |
| 6 | 74.09% |

- **2 and 3 layers are equal; from the 4th layer on, each layer costs about 0.4 points.**
- The best shapes all start with a very wide layer (2000–2700 units). **Compressing the input early is the worst choice**:
  a narrow first layer (352 → 5760) is last at every budget.

A wide first layer extracts many features from the 784 pixels, and one or two layers are enough to combine them.
Extra layers mostly added overconfidence. The final network is `784 → 2656 → 192 → 10`.

## 5. Augmentation is not free data

The professor said augmentation is worth about 10 points. I was at 77% with regularisation, so I expected about 87%.
A strong augmentation (shift ±4 px, horizontal flip, rotation ±30°) **lost 6 points** instead (72.7% vs 78.9%), with train and
validation loss almost equal (0.85 vs 0.89): the network was underfitting.

Testing one change at a time:

- **with augmentation, the regularisation was too strong**: lowering dropout from 0.5 to 0.3 (and training 40 epochs instead of 30) gave about +2 points;
- **augmentation and regularisation overlap**: both fight overfitting, so their gains do not add up. Part of the 10 points I had already taken;
- **augmentation on the fly adds no information**: every epoch still sees 20,000 drawings. It only teaches invariances, and an MLP
  pays for each one with parameters, which are capped;
- **only realistic transformations help**: a mirrored animal never appears in the validation set.

A lesson about noise: I wanted a rotation smaller than 5°. A point at the edge of the drawing (radius 14 px) moves by about r·θ,
so I chose 4.1° for exactly 1 px instead of 1.2 px. The result went from 81.22% to 80.62%. A 0.2 px difference cannot be worth
0.6 points: it was the noise of the random augmentation on one seed. After that I never trusted a single seed with augmentation.

## 6. Where the model looks, and where cutout should fall

This is the part I found most interesting, and the idea is my own.
The error analysis showed that many errors depend on one small detail: ears, snout, tail. Random cutout (erasing an 8×8 square)
often erases only background. So where should the square fall? Erasing the most important detail could force the network to use
other clues; protecting it could keep the training signal clean.

First I needed "the most important square". On the final model and all 5,000 validation drawings I compared two methods over the
same 49 squares: **occlusion** (erase the square and measure how much the loss rises) and **gradient saliency** (|∂loss/∂pixel × pixel|).

![Where the model looks: occlusion vs gradient](img/occlusion_vs_gradient.png)

- **They pick the same square in only 10% of the drawings** (chance: 2.8%; overlapping squares: 43%). The gradient describes a tiny change of a pixel;
  occlusion describes a part that really disappears, which is what cutout does. So the gradient is a poor guide here.
- **An MLP is fragile to one missing detail**: in 82% of the errors, erasing one square changes the answer, and in 51% it makes it correct.

Then the experiment: same recipe and seeds, only the cutout position changes (5 seeds, paired on the same seed and device, 80 epochs):

| Where the square falls | Accuracy vs random | Accuracy with the most important square erased |
|---|---|---|
| random (baseline) | – | 34.9% |
| always on the stroke | −0.17 | 37.1% |
| **on the most important square, by occlusion** | **−0.02** | **39.7%** |
| on the most important square, by gradient | −0.92 | 42.9% |
| away from the important squares, by gradient | −0.22 | 19.6% |

- Erasing the gradient's top square gave the most robust model, but cost almost a point of accuracy.
- Protecting the important squares halved the robustness.
- **Occlusion kept the accuracy and gave +5 points of robustness.**

At 80 epochs occlusion gave no accuracy gain. With longer training it did: **+0.3 points at 120 epochs and +0.6 at 360 epochs**,
with all 5 seeds on the same side both times. A harder task needs more time to pay off. This is why the final model uses
occlusion-guided cutout and 720 epochs.

## Other things I learned

- **Longer training was the biggest late lever**: with the same recipe, 80 epochs gave 82.2% and 360 epochs 83.6%, then the gains became small (84.1% at 1000).
- **Averaging weights (SWA) did not beat a cosine schedule to zero** (81.12% vs 81.22%): the cosine already brings the network close to the bottom of the valley.
- **The "wrong labels" were mostly right.** Removing the 200 most suspicious training drawings cost 0.2 points; most were difficult but correct (dog faces with pointed ears, rabbits that look like dogs).
- **The errors that remain** are among five four-legged animals drawn as a face or a profile: dog/pig, cat/dog, cat/pig, pig/sheep, cat/rabbit. Precision and recall are both low for dog and pig, so it is confusion, not imbalance. A CNN would be the natural next step: the deciding detail is small and local.
- **An ensemble of 5 models gave only +0.3** (and was not allowed anyway): the ceiling for this kind of network on this data is about there.

## Final model

- **Network**: `784 → 2656 → 192 → 10`, GELU, dropout 0.2 after each activation; 2,597,034 parameters, 9.91 MiB.
- **Training**: AdamW (lr 0.0014, weight decay 0.3), cosine schedule to zero, label smoothing 0.1, SAM (ρ = 0.05),
  batch 128, 720 epochs on the 20,000 training drawings; the checkpoint with the best validation accuracy (epoch 600) is kept.
- **Augmentation**: shift ±2 px, rotation ±5°, shear ±0.15, and an 8×8 cutout on half of the drawings, placed among the 10% most
  important squares according to occlusion on the current network.
- **Result**: 84.70% validation, 85.00% hidden test, macro F1 ≈ accuracy.

## Method

- **Five phases in a fixed order**, from the cheapest levers to the most specific: training → architecture → regularisation →
  augmentation → batch size. Then a staged search (single levers, combinations, 20 seeds for the finalists) when validation stopped at about 81%.
- **One registry for every run**: 2,553 runs and about 84,000 epochs, with configuration, seed, device and per-epoch curves.
  The registry refused a run whose code did not match its id. It is included in `experiments/registry.csv`.
- **Several machines at once**: Colab CPUs and T4 GPUs, and my laptop's integrated Radeon GPU with ROCm (4 processes, about
  3,000 epochs per hour). The workers shared the registry through lock files and resumed from checkpoints.

The full story, step by step and with all numbers: [docs/journey.md](docs/journey.md).

## Repository

```
notebook/sketch_recognition_mlp.ipynb   training notebook of the final model (comments in Italian)
model/model.safetensors                 weights of the submitted model
experiments/registry.csv                all 2,553 logged runs, with per-epoch curves (column guide: experiments/README.md)
analysis/                               scripts that rebuild the charts from the registry and the occlusion analysis
docs/journey.md                         the whole process, step by step (Italian: docs/percorso.md)
img/                                    charts and error analysis
```

To run the notebook: open it in Colab or locally with PyTorch. The first cell downloads the dataset and the helper library provided
with the assignment. The full run (720 epochs with occlusion-guided cutout) is long; set `EPOCHS = 5` to check that everything works.
To rebuild the charts: `python analysis/registry_figures.py` and `python analysis/where_the_model_looks.py --data quickdraw-dataset.npz`.

## Credits

The starting baseline notebook, the export library and the evaluation webapp were provided with the assignment.
The changes and analyses described here are my own work.

**Dataset:** [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) by Google, CC BY 4.0. No data is stored in this
repository; the images in `img/` show a few drawings for illustration.
