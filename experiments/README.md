# Experiment registry

`registry.csv` holds every logged training run: **2,553 runs** of 388 configurations, one row per run (configuration × seed × device).

The registry starts with Phase 2. Phase 1 (about 65 runs on CPU) and the final 560- and 720-epoch runs were done outside it. Their numbers are in [docs/journey.md](../docs/journey.md) and in the notebook.

## Columns

| Column | Meaning |
|---|---|
| `experiment` | configuration id (see below) |
| `phase`, `stage` | project phase (2, 3, 4, 6, 7; the few batch-size runs of phase 5 are logged under 4) and stage of the staged search |
| `seed` | training seed (initialisation and batch order). The train/validation split is always seed 42 |
| `device` | CPU or GPU that ran it. The same seed on different devices gives different numbers |
| `best_val_acc` | best validation accuracy over the epochs (0–1) |
| `val_loss_at_best`, `best_epoch` | validation loss and epoch at the best accuracy |
| `last_epoch_val_acc` | validation accuracy at the last epoch |
| `n_params`, `model`, `optimizer`, `scheduler`, `loss`, `epochs`, `batch_size`, `lr`, `augmentation` | configuration |
| `timestamp_utc`, `duration_s` | when it ran and how long it took |
| `train_loss_per_epoch`, `val_loss_per_epoch`, `val_acc_per_epoch` | curves, one value per epoch (train loss on 5,000 clean training drawings, plain cross-entropy) |

## Reading a configuration id

`F6-2656-192-GELU-wd0.3+do0.2+ls0.1+lr0.0014+sh2+rot5+tg0.15+cut8-80ep`

| Part | Meaning |
|---|---|
| `F6` | phase 6 (the staged search) |
| `2656-192-GELU` | hidden layers and activation |
| `wd0.3` | AdamW weight decay |
| `do0.2` | dropout after each activation (`do0.3_0.5_0.6` = one value per layer) |
| `di0.1` | dropout on the input pixels |
| `ls0.1` | label smoothing |
| `lr0.0014` | learning rate (default 0.002) |
| `sh2`, `rot5`, `fl0.5` | shift ±2 px, rotation ±5°, horizontal flip with probability 0.5 |
| `tg0.15` | shear ±0.15 (`tg` from the Italian *taglio*) |
| `sc0.1` | per-axis scale ±10% |
| `el1`, `el2` | elastic deformation ±1 / ±2 px |
| `cut8` | 8×8 cutout on half of the drawings, random position |
| `cut8oc` | cutout guided by occlusion (the final choice) |
| `cut8tr` | cutout always on the stroke |
| `cut8hi`, `cut8lo` | cutout on / away from the most salient square by gradient |
| `cut8o2` | occlusion, with two 4×4 squares in the second half of training |
| `bs64`, `bs256` | batch size (default 128) |
| `swa30` | weight averaging (SWA) from epoch 30 |
| `oof1`…`oof3` | out-of-fold runs used to score suspicious labels |
| `pul200` | 200 most suspicious labels removed (`pul` from the Italian *pulizia*, cleaning) |
| `80ep` | number of epochs |
| `xeon` | run repeated on an Intel Xeon CPU to check reproducibility |
| `salto` | an external reference configuration (784-1024-1024-512-10) |
| `F2-rif` | Phase 2 reference (784-128-10 ReLU; `rif` = *riferimento*) |
| `singolo-1`…`5` | single-change runs of Phase 3, numbered in the order they were run |

## Rebuilding the charts
```bash
python analysis/registry_figures.py
```
