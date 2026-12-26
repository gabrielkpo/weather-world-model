# Results

Every number below is read from a versioned run record. Hypotheses are those of [PROTOCOL.md](PROTOCOL.md), including its amendments.

## Records and commits

Each record's `code_commit` is the last commit of the pull-request branch on which it was produced. Pull requests are squash-merged, so these commits are not ancestors of `main`; the same code is on `main` in the squash commit of the pull request that added the record:

| Record | Added by |
|---|---|
| `results/calibration/calibration-full.json` | #7, calibrate the three diagnostics on simulated systems |
| `results/qg/qg-full.json` | #13, measure predictability, arrow of time and physical readouts on the QG world |
| `results/calibration/calibration-stochastic.json` | #14, add stochastic predictor and rollout readouts (amendment 3) |
| `results/exploratory/arrow-probe-qg.json` | #16, show that the arrow-of-time probe reads propagation direction (amendment 4) |
| `results/qg/qg-amendment3.json` | #21, report W-R and W-S on the QG world (amendment 3) |
| `results/qg/qg-energy-long.json` | #24, record QG data on a stationary flow (amendment 5) |
| `results/qg/qg-stationary.json` | #25, report step 2 on a stationary QG flow (amendment 5) |
| `results/exploratory/energy-readout-qg.json` | #26, show that GroupNorm erases the field amplitude the energy probes need |
| `results/exploratory/contraction-lorenz.json` | #37, training variants against latent contraction on Lorenz-96; produced on `main` commit `768589e` with the script not yet committed (`code_dirty`), committed unchanged here apart from lint fixes |
| `results/exploratory/contraction-lorenz-sweep.json` | #39, regularisation sweep on Lorenz-96; produced on branch commit `057f059` |
| `results/exploratory/contraction-lorenz-controls.json` | #39, prediction and direction controls of the Lorenz-96 variants; produced on branch commit `ed1191c` |
| `results/exploratory/contraction-qg.json` | #39, the Lorenz-96 settings on the QG world; produced on branch commit `8b85aa9` |
| `results/exploratory/contraction-qg-latent.json` | #39, latent-size sweep on the QG world; produced on branch commit `a99131a` |
| `results/qg/qg-stationary-nonorm.json` | #34, step-2 rerun with an encoder without normalisation (amendment 6); produced on branch commit `bfa52fa` |
| `results/qg/qg-vjepa2.json` | #35, frozen V-JEPA 2 on the QG world (W-V, amendment 2); produced on `main` commit `e760675` on a Kaggle T4 |
| `results/exploratory/arrow-symmetry-vjepa2.json` | #36, arrow-of-time symmetry controls for frozen V-JEPA 2; produced on branch commit `1ec0f61` on a Kaggle T4 |
| `results/exploratory/arrow-symmetry-vjepa2-waves-damped_waves.json` | #38, reversible and damped wave controls of amendment 8; produced on branch commit `c81fb08` on a Kaggle T4 |
| `results/sevir/subset-manifest.json` | #43, the reduced SEVIR VIL subset (amendment 9); produced on branch commit `5f9eff7` in a Kaggle CPU notebook |
| `results/exploratory/contraction-lorenz-confirm.json` | #44, the Lorenz-96 fix on unused seeds (amendment 10); produced on branch commit `e537c94` |
| `results/exploratory/direction-lorenz.json` | #44, calibration of the direction-of-growth measure on seeds 0 to 2; produced on branch commit `ed77b5f` |
| `results/exploratory/direction-lorenz-confirm.json` | #44, direction of error growth on unused seeds (amendment 11); produced on branch commit `83d8116` |
| `results/exploratory/contraction-qg-predictor.json` | #44, longer training and a wider predictor on the QG world; produced on branch commit `cac03f7` in Kaggle CPU notebooks |
| `results/exploratory/contraction-qg-grid.json` | #44, one-at-a-time grid on the QG world; produced on branch commit `0b49853` in Kaggle CPU notebooks |
| `results/exploratory/contraction-qg-controls.json` | #44, untrained-weight, rollout and direction controls of the stronger weights on the QG world; produced on branch commit `e872ae9` in Kaggle CPU notebooks |
| `results/exploratory/contraction-lorenz-stats.json` | #44, long-term statistics losses on Lorenz-96; produced on branch commit `ef5a803` |
| `results/exploratory/direction-lorenz-stats.json` | #44, direction of error growth of the same variants; produced on branch commit `e872ae9` |
| `results/exploratory/contraction-qg-spacing.json` | this pull request, time between snapshots on the QG world; produced on branch commit `4260933` in Kaggle CPU notebooks |

Records carry no data hash and no bootstrap intervals; uncertainty is the minimum to maximum over seeds (protocol amendment 7).

## Step 1: Lorenz-96 proof of concept

Run record: [`results/calibration/calibration-full.json`](../results/calibration/calibration-full.json) (code commit `b183320`, profile `full`, seeds 0, 1, 2, CPU). Reproduce with:

```bash
uv run python -m weather_world_model.calibration.run --profile full --out results/calibration
```

The calibration model is the small frame-level JEPA (MLP encoder, residual MLP predictor, EMA target, variance-covariance regularisation, latent dimension 32, 4 000 training steps). No run collapsed. Each diagnostic is also run on the true system ("oracle": identity encoder and true dynamics) to separate errors of the diagnostic code from errors of the learned model; only the JEPA values decide the hypotheses.

| Hypothesis | Criterion | Oracle | Small JEPA (3 seeds) | Verdict |
|---|---|---|---|---|
| H0-A, predictability | growth rate within 30 % of the leading Lyapunov exponent of Lorenz-96 (reference 1.68 to 1.70 per time unit) | 1.70 to 1.74 | −0.03 to 0.13 (relative error 0.93 to 1.02) | **not supported** |
| H0-B, modes | DMD eigenvalue moduli within 10 % of the generating map | exact (error < 1e-4) | max relative error 0.055 to 0.074, one-step R² 0.91 to 0.92 | **supported**, with a caveat |
| H0-C, arrow of time | probe > 80 % on Lorenz-96 and < 60 % on a reversible oscillator | 100 % and 49 to 52 % | 91 to 95 % and 51 to 52 % | **supported** |

### What this says

- **The diagnostics themselves work.** On the true systems, diagnostic A recovers the Lyapunov exponent, diagnostic B recovers the eigenvalues exactly, and diagnostic C separates irreversible from reversible dynamics.
- **The small JEPA does not reproduce chaotic error growth.** Its latent rollouts barely diverge: after 120 steps (6 time units), the normalised separation stays below 0.002 of the saturation level, while the true system saturates after about 3 time units. The learned predictor is contractive. This matches what is reported for AI weather models and for learned Lorenz-96 emulators, whose error growth is too slow, and it is the question diagnostic A will ask of the radar models.
- **The modes criterion passes, but the growth is lost.** Moduli are within 7.4 % of the truth, yet the growing pair (modulus 1.02) is estimated at 0.96 to 0.97: below one, so the latent dynamics damp a mode that grows. A criterion on modulus error alone hides this, so the run record now also states, for each mode, whether growth stays growth and decay stays decay (`growth_preserved`): the growing pair is lost in all three seeds, the decaying and near-unit pairs are kept.
- *Caveat added on 2026-11-26 (protocol amendment 4):* on the QG world the same probe turned out to read the direction of wave propagation rather than irreversibility. Lorenz-96 waves also have a preferred direction and no mirrored control was run here, so the result below may reflect propagation only.
- **The arrow of time is readable in the latent space,** with clip statistics that change sign under time reversal. The same probe on raw latent differences stays at chance (46 to 49 % on Lorenz-96), as expected for a stationary process.
- *Caveats on the evaluation (added on 2026-11-27).* For H0-C, the encoder is trained on all clips and the probe is split 70 / 30 by clip index, not by run, so clips from one trajectory can fall on both sides of the split. For H0-B, the R² and the DMD eigenvalues are computed on the data the linear map was fitted on (in-sample). The verdicts stand as measured, with these caveats.

### Consequence for the protocol

H0-A is not supported, so, as written in the protocol, diagnostic A is not applied to radar in this form. Next options, to be decided before any radar measurement and logged as an amendment:

1. treat the contraction itself as the finding and measure it on the radar models with the oracle-validated code (the diagnostic is correct; the model is what fails);
2. train the calibration JEPA with a multi-step rollout loss and check whether chaotic growth appears;
3. drop diagnostic A.

Decision (2026-11-26, protocol amendment 2): option 2 is taken. Every later model is trained with both a one-step and a multi-step latent rollout loss, the multi-step model is rerun on Lorenz-96, and diagnostic B is withdrawn.

*Exploratory, not a recorded run (protocol amendment 7).* The multi-step rerun on Lorenz-96 was only done with `scripts/compare_rollout_loss.py`, on one seed (seed 0, sizes of the `full` profile), whose output is printed and not recorded: latent growth rate at ε = 1e-3 of 0.106 with k = 1 and 0.093 with k = 8, against a leading Lyapunov exponent of 1.694. On this seed the multi-step loss does not restore chaotic error growth.

### Stochastic predictor (hypothesis L-S, protocol amendment 3)

Run record: [`results/calibration/calibration-stochastic.json`](../results/calibration/calibration-stochastic.json) (code commit `0907742`, profile `full`, seeds 0, 1, 2, CPU). Reproduce with:

```bash
uv run python -m weather_world_model.calibration.run --profile full --stochastic --out results/calibration
```

Per seed, two models are trained on the same Lorenz-96 data for the same 4 000 steps: the deterministic one-step JEPA of H0-A (its values in this record are identical to those of the calibration record) and a stochastic variant whose predictor also receives a noise vector of dimension 8 and is trained with the two-sample energy score. No run collapsed (final latent std 0.99 to 1.02). The stochastic model is measured in two ways: sensitivity (clean and perturbed rollouts driven by the same noise sequence, ε = 1e-3, growth-window rule of diagnostic A), which decides L-S, and ensemble spread (8 rollouts from the same state with independent noise, mean distance between pairs of members, same normalisation), which is reported.

| Seed | Lyapunov reference | Deterministic growth rate | Stochastic sensitivity growth rate | Stochastic relative error |
|---|---|---|---|---|
| 0 | 1.69 | 0.12 | −0.26 | 1.15 |
| 1 | 1.68 | −0.03 | −0.19 | 1.11 |
| 2 | 1.70 | 0.13 | −0.15 | 1.09 |

Rates are per time unit. **L-S is not supported**: the criterion asks for a sensitivity growth rate within 30 % of the Lyapunov exponent and closer to it than the deterministic model; the stochastic rate is negative on every seed and further from the reference than the deterministic one (relative error 1.09 to 1.15 against 0.93 to 1.02). At ε = 1e-2 the sensitivity rates are the same (−0.27 to −0.16).

Ensemble spread, as a fraction of the saturation distance (range over seeds): 0.20 to 0.21 after one step, 0.28 after two, 0.55 to 0.57 after 10 steps (0.5 time units), 0.81 to 0.90 after 40 steps, 0.96 to 1.11 after 120 steps. The spread passes the 0.3 ceiling of the growth-window rule at the third step, so the fitted rate (6.4 to 6.7 per time unit) rests on two points and is not an exponential growth rate.

#### What this says

- **Noise does not make the predictor sensitive to its initial state.** With the noise sequence held fixed, two rollouts started 0.1 % apart come closer over time, slightly faster than with the deterministic model: the stochastic predictor is still a contraction in its latent argument. A proper score for the next-step distribution does not, by itself, teach the map to amplify small differences.
- **The model does produce diverse futures, but through the noise, not through chaos.** Members of an ensemble started from the same state are a fifth of the saturation distance apart after a single step and reach the saturation distance after 2.5 to 6 time units. The true system needs about 4 time units to bring a 0.1 % perturbation to half of saturation, starting slowly and accelerating; the model's spread jumps at the first step and then grows ever more slowly. The uncertainty is injected at each step rather than grown from the initial error.
- **Consequence.** Neither the deterministic nor the stochastic one-step model reproduces chaotic error growth on Lorenz-96. The stochastic variant is still measured on the QG world (W-S), as planned.

### Exploratory: training variants against latent contraction

Not a protocol result. Record: [`results/exploratory/contraction-lorenz.json`](../results/exploratory/contraction-lorenz.json) (calibration data and profile `full`, seeds 0, 1, 2, CPU, 8 min). Growth rate of diagnostic A at ε = 10⁻³ (stochastic models: twin rollouts sharing one noise sequence); the leading Lyapunov exponent is 1.68 to 1.70. Reproduce with `uv run python scripts/explore_contraction_lorenz.py --out results/exploratory`.

| Variant | Growth rate (seeds 0, 1, 2) |
|---|---|
| One-step, deterministic (calibration model) | 0.00, 0.04, 0.24 |
| One-step, stochastic (amendment 3 model) | −0.23, −0.15, −0.04 |
| Variance and covariance terms ×10, also on predicted latents, deterministic | 0.53, 0.47, 0.48 |
| Same, stochastic | 0.19, 0.02, 0.04 |
| Stochastic, energy score over 8-step rollouts | −0.34, −0.38, −0.33 |
| Stochastic, noise added to the latent state before the dynamics, one-step | −0.21, −0.26, −0.17 |
| Same, 8-step rollouts | −0.21, −0.30, −0.25 |
| Deterministic, forcing 6 to 10 across trajectories (measured at forcing 8) | 0.08, −0.05, −0.03 |

- **Only the stronger regularisation moves the growth rate,** to about 0.5 on all three seeds, still about 30 % of the true exponent. No variant collapsed.
- **The stochastic models spread without being sensitive.** Their ensemble spread grows at 6.4 to 6.9, about four times the true exponent, while their sensitivity to the initial state is negative: the spread comes from the injected noise, not from the dynamics. Putting the noise in the latent state does not change this.
- **The 8-step energy score makes contraction worse,** and varying the forcing lets a ridge probe read it from the latents (R² 0.43 to 0.55) without changing the growth rate.
- One training length and hand-set weights; the strength of the regularisation is not swept here.

### Exploratory: regularisation sweep and controls on Lorenz-96

Not a protocol result. Records: [`contraction-lorenz-sweep.json`](../results/exploratory/contraction-lorenz-sweep.json) and [`contraction-lorenz-controls.json`](../results/exploratory/contraction-lorenz-controls.json) (calibration data, profile `full`, seeds 0, 1, 2, CPU, 7 and 10 min). Deterministic one-step model; the variance and covariance weights are multiplied by the factor shown (default 1 and 0.04), applied to the encoder latents only or also to the predicted latents. Leading Lyapunov exponent 1.68 to 1.70. Reproduce with `uv run python scripts/explore_contraction_lorenz.py --sweep` and `--all-deterministic`.

| Variant | Growth rate in the latent | Growth rate in the probed state | State R² | Forecast skill at 10 steps |
|---|---|---|---|---|
| Default weights | 0.00 to 0.24 | 0.03 to 0.22 | 0.50 to 0.51 | 0.44 to 0.48 |
| ×10, latent only | 1.01 to 1.15 | 1.03 to 1.19 | 0.74 to 0.76 | 0.52 to 0.53 |
| ×100, latent only | 1.21 to 1.53 | 1.21 to 1.50 | 0.75 to 0.79 | 0.43 to 0.46 |
| ×100, latent only, latent of 64 | 1.42 to 1.74 | 1.41 to 1.65 | 0.81 to 0.84 | 0.34 to 0.42 |
| ×100, also on predictions | 0.10 to 0.38 | 0.15 to 0.40 | 0.76 to 0.77 | 0.07 to 0.10 |

- **Stronger variance and covariance terms on the encoder latents bring the growth rate to the true exponent.** With ×100 and a latent of 64 it reaches 1.42 to 1.74 against 1.68 to 1.70. Applied also to the predicted latents, the same terms make it fall again and destroy the forecasts.
- **The separation grows in directions of the true state.** A ridge probe reads the 40 state variables from the latent; measured through it, the growth rate is the same as in the latent, and the state is read better (R² up to 0.84 against 0.51).
- **Short-range forecasts are kept.** Skill against persistence at 10 steps is 0.52 to 0.53 at ×10 against 0.44 to 0.48 by default. A model whose errors grow at the true rate forecasts further horizons less well (0.34 to 0.42 for the closest growth rate), as expected of a chaotic system.
- Hand-set weights, one training length, one system.

### Confirmation of the Lorenz-96 fix on unused seeds (protocol amendment 10)

Record: [`contraction-lorenz-confirm.json`](../results/exploratory/contraction-lorenz-confirm.json) (code commit `e537c94`, clean tree, profile `full`, seeds 3, 4, 5, CPU). The setting `det_k1_reg100_dim64` (×100 on the encoder latents only, latent of 64) was frozen and the criterion written in the protocol before this run; the seeds draw new trajectories and new weights. Reproduce with `uv run python scripts/explore_contraction_lorenz.py --confirm`.

| Seed | Lyapunov reference | Growth rate in the latent | Relative error | Growth rate in the probed state | State R² | Forecast skill at 10 steps |
|---|---|---|---|---|---|---|
| 3 | 1.70 | 1.41 | 0.17 | 1.39 | 0.81 | 0.38 |
| 4 | 1.68 | 1.34 | 0.20 | 1.28 | 0.80 | 0.38 |
| 5 | 1.67 | 1.42 | 0.15 | 1.35 | 0.82 | 0.40 |

- **Supported as written, but the criterion is too weak (found after the run, 2026-12-11).** The growth rate is within 30 % of the Lyapunov exponent on every seed (worst relative error 0.20). No model collapsed. The criterion had no random-weight control: measured afterwards on seeds 0 and 1, the same architecture with untrained weights gives a latent growth rate of 1.29 and 1.41 and a state R² of 0.78, as close to the targets as the trained model. A random residual predictor separates nearby states too, so the growth rate alone does not show that the dynamics were learned. Only the forecast skill separates the two (0.38 to 0.40 trained, −162 random at 10 steps). A stronger test, on the direction in which errors grow, is planned as amendment 11.
- **It replicates, a little lower.** On these seeds the rate is 1.34 to 1.42, against 1.42 to 1.74 on the seeds the setting was chosen on: part of the earlier closeness was selection, the effect itself holds.
- The state R² (0.80 to 0.82) and the forecast skill at 10 steps (0.38 to 0.40) match the exploratory values. Lorenz-96 only: the same setting does not carry over to the QG world (next section).

### Direction of error growth on Lorenz-96 (protocol amendment 11)

Record: [`direction-lorenz-confirm.json`](../results/exploratory/direction-lorenz-confirm.json) (code commit `83d8116`, clean tree, profile `full`, seeds 6, 7, 8, CPU); calibration on seeds 0 to 2 in [`direction-lorenz.json`](../results/exploratory/direction-lorenz.json). Median |cos| between the model's twin separation (read through the state probe) and the simulator's, at 5 frames. Criterion and threshold were written in the protocol before this run. Reproduce with `uv run python scripts/explore_lorenz_direction.py --seeds 6 7 8 --name direction-lorenz-confirm`.

| Seed | Trained | Untrained weights | Ceiling (perfect predictor) | Normalised score |
|---|---|---|---|---|
| 6 | 0.38 | 0.16 | 0.84 | 0.32 |
| 7 | 0.39 | 0.17 | 0.81 | 0.35 |
| 8 | 0.34 | 0.18 | 0.81 | 0.25 |

- **Not supported.** The normalised score is 0.25 to 0.35, below the 0.5 required on every seed.
- **The model learned part of the direction, not most of it.** Its errors are aligned with the true ones well above chance and above the untrained model on every seed, but it recovers about a third of what its encoder and probe allow (the ceiling of 0.81 to 0.84 shows that the latent keeps the direction; the predictor loses most of it).
- **Reading of amendments 10 and 11 together:** on Lorenz-96 the fixed setting gives errors that grow at nearly the right rate, and in partly the right directions, over a short window (5 frames, 0.25 time units). The rate alone is matched by random weights; the direction is not, but it is only partly learned. The predictor, not the encoder, is where the information is lost.

### Exploratory: long-term statistics losses on Lorenz-96

Not a protocol result. Records: [`contraction-lorenz-stats.json`](../results/exploratory/contraction-lorenz-stats.json) and [`direction-lorenz-stats.json`](../results/exploratory/direction-lorenz-stats.json) (calibration data, profile `full`, seeds 0, 1, 2, CPU). One term is added to the loss of the deterministic one-step model, with weight 1: the model is rolled out for 32 steps from an encoded state and its latents are compared with the target latents of the real window, either by a maximum mean discrepancy over the second half of the window (RBF kernel, median bandwidth) or by the squared difference of the log temporal power spectra. Each term is tried on the default weights and on the fixed setting of amendment 10 (×100, latent 64). Leading Lyapunov exponent 1.68 to 1.70; the direction score is the normalised score of amendment 11, used here as a yardstick on seeds already seen. Reproduce with `uv run python scripts/explore_contraction_lorenz.py --variants det_k1_mmd det_k1_spectrum det_k1_reg100_dim64_mmd det_k1_reg100_dim64_spectrum --name contraction-lorenz-stats` and, for one variant, `uv run python scripts/explore_lorenz_direction.py --variant det_k1_mmd --name direction-det_k1_mmd`.

| Variant | Growth rate (seeds 0, 1, 2) | State R² | Forecast skill at 10 steps | Direction score |
|---|---|---|---|---|
| Default weights, discrepancy term | 0.17, 0.03, −0.05 | 0.50 to 0.51 | 0.28 to 0.36 | 0.10, 0.16, 0.12 |
| Default weights, spectrum term | 0.05, 0.06, 0.03 | 0.50 to 0.51 | 0.26 to 0.29 | 0.22, 0.15, 0.18 |
| ×100, latent 64, discrepancy term | `NaN` on every seed | 0.81 to 0.84 | 0.33 to 0.39 | 0.23, 0.16, 0.15 |
| ×100, latent 64, spectrum term | 0.25, 0.18, 0.85 | 0.80 to 0.83 | 0.09 to 0.32 | 0.17, 0.12, 0.15 |

- **Neither term brings the growth rate up.** On the default weights it stays at −0.05 to 0.17, as without the term (0.00 to 0.24). Added to the ×100 setting, the spectrum term lowers it from 1.42 to 1.74 to 0.18 to 0.85, and the discrepancy term gives a growth fit that returns `NaN` on all three seeds; the cause of the `NaN` is not isolated.
- **The direction of growth is not better learned.** The score is 0.10 to 0.23 in every variant, against 0.25 to 0.35 for the ×100 setting alone (amendment 11, other seeds) and 0.5 required.
- **Forecasts get worse.** Skill at 10 steps is 0.26 to 0.36 on the default weights against 0.44 to 0.48 without the term.
- One weight, one rollout length, and statistics computed in the latent of a moving target encoder; these terms were not tuned. The result says that this implementation does not help, not that matching long-term statistics cannot.

### Exploratory: the same settings on the QG world

Not a protocol result. Records: [`contraction-qg.json`](../results/exploratory/contraction-qg.json) and [`contraction-qg-latent.json`](../results/exploratory/contraction-qg-latent.json) (QG data of the full profile, encoder without normalisation, one-step model, seeds 0, 1, 2, CPU, 1 h 30 and 1 h). True growth rate 0.97; the reference is the one-step model of `qg-stationary-nonorm.json`. Reproduce with `uv run python scripts/explore_contraction_qg.py` (`--latent-sweep` for the second record).

| Variant | Growth rate | Kinetic energy R² | Arrow of time |
|---|---|---|---|
| Reference (default weights, latent 32) | 0.28 to 0.44 | 0.20 to 0.46 | 62 to 74 % |
| ×10 | −0.08 to 0.18 | 0.24 to 0.53 | 64 to 67 % |
| ×100 | 0.11 to 0.34 | 0.39 to 0.70 | 68 to 80 % |
| ×100, latent 64 | 0.20 to 0.32 | 0.55 to 0.64 | 58 to 74 % |
| ×10, latent 128 | 0.01, then no growth | 0.03 to 0.20 | 55 to 66 % |
| ×10, latent 256 | no growth | 0.03 to 0.13 | 69 to 74 % |

- **The Lorenz-96 settings do not carry over.** No variant reaches the reference growth rate; with latents of 128 and 256 the separation stays flat over the 150 steps (the growth fit returns `NaN`).
- **Energies become more readable** with ×100 (kinetic energy R² up to 0.70, against 0.75 for the random-weight encoder), so the terms do keep amplitude information.
- One training length (3 000 steps) for every latent size; a longer training of the larger latents is not tested.

### Exploratory: predictor width, training length and regularisation on the QG world

Not a protocol result. Records: [`contraction-qg-predictor.json`](../results/exploratory/contraction-qg-predictor.json) and [`contraction-qg-grid.json`](../results/exploratory/contraction-qg-grid.json) (QG data of the full profile, encoder without normalisation, one-step model, seeds 0, 1, 2). Each variant changes one setting of the reference (predictor width 128, default weights, 3 000 steps, latent 32) and ran in its own Kaggle CPU notebook, with the package installed from the commit of the record; the per-notebook records are merged unchanged. The simulation ran on another CPU than the reference, so the snapshots differ with the same statistics (stationarity check passed, 0.9 % drift); the true growth rate on these data is 0.94, against 0.97 for the reference. The grid was fixed before the runs and is reported whole. Reproduce one variant with `uv run python scripts/explore_contraction_qg.py --variants k1_reg300 --name contraction-qg-k1_reg300`.

| Variant | Growth rate (seeds 0, 1, 2) | Kinetic energy R² | Arrow of time | Arrow of time, mirrored control |
|---|---|---|---|---|
| Reference (previous section) | 0.28 to 0.44 | 0.20 to 0.46 | 62 to 74 % | |
| 1 000 steps | 0.24, 0.37, 0.24 | 0.55 to 0.67 | 68 to 80 % | 48 to 58 % |
| 6 000 steps | 0.03, 0.08, 0.04 | 0.50 to 0.65 | 52 to 58 % | 43 to 58 % |
| 10 000 steps | 0.11, 0.14, 0.24 | 0.47 to 0.63 | 50 to 60 % | 51 to 53 % |
| Predictor width 64 | 0.33, 0.37, 0.28 | 0.34 to 0.68 | 67 to 86 % | 61 to 62 % |
| Predictor width 256 | 0.09, 0.05, −0.04 | 0.44 to 0.52 | 73 to 96 % | 49 to 53 % |
| Predictor width 512 | 0.36, 0.06, 0.06 | 0.28 to 0.61 | 65 to 81 % | 49 to 67 % |
| Predictor width 1024 | 0.07, 0.12, 0.08 | 0.37 to 0.46 | 61 to 92 % | 52 to 55 % |
| Weights ×3 | 0.17, 0.29, 0.22 | 0.37 to 0.51 | 64 to 81 % | 52 to 60 % |
| Weights ×30 | 0.16, 0.22, −0.22 | 0.30 to 0.69 | 58 to 84 % | 56 to 67 % |
| Weights ×300 | 0.61, 0.82, 1.08 | 0.50 to 0.58 | 71 to 80 % | 55 to 58 % |

- **A wider or longer-trained predictor contracts more, not less.** The growth rate falls from 0.24 to 0.37 at 1 000 steps to 0.03 to 0.08 at 6 000 and 0.11 to 0.24 at 10 000, and from 0.28 to 0.37 at width 64 to 0.07 to 0.12 at width 1024. The contraction is not a lack of capacity or of training. With longer training the arrow-of-time probe also falls to chance (50 to 60 %).
- **Weights up to ×100 change nothing; ×300 brings the growth rate to 0.61 to 1.08 against 0.94.** This is not yet evidence that the dynamics are learned: on Lorenz-96 the same architecture with untrained weights reached the true rate too (section above). It needs the untrained-weight control on the QG world, a forecast check against persistence, and a rerun on unused seeds with a criterion fixed beforehand. The first two are in the next section, and the value does not survive them.
- **Energies stay less readable than from random weights** in every variant (kinetic energy R² at most 0.69, against 0.70 to 0.83 for the random-weight encoder of the reference record).
- No model collapsed. One seed set, hand-set grid, a reference trained on another realisation of the data.

### Exploratory: untrained-weight, forecast and direction controls on the QG world

Not a protocol result. Record: [`contraction-qg-controls.json`](../results/exploratory/contraction-qg-controls.json) (same data, model and seeds as the grid above, one variant per Kaggle CPU notebook, records merged unchanged; true growth rate 0.94). The reference and the weights ×100 to ×3000 are trained again, and three controls are added for every seed. *Untrained* is the same architecture at its initial weights, through every measure. *Forecast* reads the kinetic energy from rolled-out latents with the probe of the encoder latents, against persistence. *Direction* uses 96 pairs of simulator twins (a start state and a copy perturbed by 10⁻³) encoded at several horizons: the model's twin separation, rolled out from the two encoded starts, is compared with the separation of the encoded true twins by its cosine (1 for a perfect predictor; *unchanged* is a predictor that changes nothing) and by its norm relative to the start. Over 10, 20 and 40 frames the true separation is multiplied by 2.0 to 2.5, 4.5 to 6.4 and 33 to 41. Reproduce one variant with `uv run python scripts/explore_contraction_qg.py --controls --variants k1_reg300 --name contraction-qg-controls-k1_reg300`.

| Model | Growth rate (seeds 0, 1, 2) | Separation after 10 frames | Separation after 40 frames | Cosine at 5 frames, model / unchanged | Kinetic energy R² at 5 frames, rollout / persistence |
|---|---|---|---|---|---|
| Untrained weights | 0.76, 0.59, 0.68 | ×1.11 to 1.17 | ×3.3 to 7.9 | 0.07 to 0.09 / 0.07 to 0.10 | below −38 000 / 0.70 to 0.80 |
| Reference | 0.25, 0.53, 0.38 | ×0.86 to 0.96 | ×1.35 to 1.65 | 0.16 to 0.30 / 0.19 to 0.30 | −1.72 to −0.01 / 0.44 to 0.59 |
| Weights ×100 | 0.34, 0.14, 0.11 | ×0.74 to 0.79 | ×0.51 to 0.66 | 0.08 to 0.27 / 0.09 to 0.26 | 0.33 to 0.52 / 0.36 to 0.60 |
| Weights ×300 | 0.61, 0.82, 1.08 | ×0.88 to 0.94 | ×2.9, 1.8, 434 | 0.11 to 0.23 / 0.09 to 0.22 | 0.48 to 0.56 / 0.49 to 0.57 |
| Weights ×1000 | 0.60, 0.92, 0.87 | ×1.00 to 1.03 | ×1.7, 33, 15 | 0.16 to 0.28 / 0.15 to 0.28 | 0.38 to 0.57 / 0.44 to 0.68 |
| Weights ×3000 | 1.48, 1.36, 1.21 | ×1.02 to 1.15 | ×6 × 10⁶ to 2 × 10⁹ | 0.15 to 0.22 / 0.17 to 0.23 | 0.19 to 0.57 / 0.36 to 0.68 |

- **The ×300 growth rate is not evidence of learned dynamics.** Untrained weights give 0.59 to 0.76 against 0.94, as close to the truth as ×300 (0.61 to 1.08), and at ×3000 the rate is 1.21 to 1.48, above the truth. The rate crosses the true value as the weight grows; it does not settle on it.
- **The separation does not grow when the true one does.** Over the first 20 frames the true separation is multiplied by about 5 and the model's by 0.63 to 1.26 up to ×1000 (1.55 to 1.87 at ×3000). With the stronger weights it then grows abruptly and unevenly across seeds (×1.8 to ×434 at 40 frames for ×300, above 10⁶ for ×3000). The fit window ends at 28 to 59 frames for these weights (76 for the truth), so the fitted rate averages a flat start and this late blow-up.
- **The predictor adds no direction.** At every horizon and for every variant the cosine of the model's separation with the true one equals, within 0.04 at 1 to 5 frames, that of a predictor that changes nothing. At one frame both are 0.80 to 0.87, because the separation has not turned yet; by 10 frames both are within 0.11 of zero.
- **No trained model forecasts better than persistence.** Kinetic energy read from the rollout equals persistence within 0.02 at one frame for the weights ×300 and above (0.55, 0.50, 0.58 against 0.56, 0.50, 0.58 at ×300) and is below it at 5 and 10 frames in every variant and seed. No other diagnostic with a persistence R² above 0.1 is forecast better by more than 0.02.
- **The untrained encoder is the better representation on these probes.** Kinetic energy is read at R² 0.76 to 0.85 from random weights against 0.37 to 0.71 from the trained encoders, and the arrow-of-time probe reaches 90 to 93 % (mirrored control 48 to 61 %) against 63 to 89 %. Its rollout is meaningless (its latents have a standard deviation near 10⁻³ and the probe diverges on them), so this concerns the encoder only.
- **Reading.** On this world the trained one-step predictor behaves as a predictor that changes nothing: same forecasts as persistence, same separation direction, no growth. Consecutive frames are 0.1 time units apart and the true latent separation changes by 0.98 to 1.03 in one frame, so copying the present is already a good one-step answer. A longer step between snapshots is tested in the next section and does not change it.
- One seed set, already used to pick ×300; one rollout sampled per start for the forecast control; the reference of this record (0.25 to 0.53) is trained on the same data as the other rows, unlike the reference of the grid above.

### Exploratory: time between snapshots on the QG world

Not a protocol result. Record: [`contraction-qg-spacing.json`](../results/exploratory/contraction-qg-spacing.json) (reference one-step model, seeds 0, 1, 2, one spacing per Kaggle CPU notebook, per-notebook records kept unchanged). One snapshot is kept every 1, 2, 5 or 10 of the profile's, with the same number of snapshots per run, so only the time between two snapshots changes (0.1 to 1.0 time units); each spacing has its own simulated data and its own measured truth. The controls are those of the section above, plus a *latent skill*: on the test runs, the squared error of the predicted latent against the latent of the next snapshot, relative to that of a predictor that changes nothing (1 is perfect, 0 is no better than copying the present). The explanation under test, the three signs that would support it and the grid were written in the script before the runs (commit `fb0db6e`): if the predictor copies the present because consecutive snapshots are too close, then with more time between them the latent skill at one snapshot becomes clearly positive, the kinetic energy read from the rollout beats persistence, and the model's twin separation grows and turns with the true one. The record is the second run of the grid: the first (commit `fb0db6e`) was read, the latent skill against the target encoder was added because the skill against the online encoder was negative, and the four notebooks were run again (commit `4260933`); every other number is identical in the two runs. The latent skill is therefore not a measure fixed before any result was seen. Reproduce one spacing with `uv run python scripts/explore_contraction_qg.py --controls --variants k1_ref --frame-spacing 5 --name contraction-qg-spacing5`.

| Time between snapshots | Growth rate: truth | Growth rate: model (seeds 0, 1, 2) | Growth rate: untrained weights | Separation after one snapshot, truth / model | Cosine at one snapshot, model / unchanged | Kinetic energy R² at one snapshot, rollout / persistence | Latent skill at one snapshot |
|---|---|---|---|---|---|---|---|
| 0.1 (×1) | 0.94 | 0.25, 0.53, 0.38 | 0.76, 0.59, 0.68 | ×1.02 to 1.03 / ×0.94 to 0.97 | 0.80 to 0.82 / 0.80 to 0.85 | 0.47, 0.37, 0.48 / 0.50, 0.47, 0.59 | 0.15, 0.46, 0.18 |
| 0.2 (×2) | 0.94 | 0.08, 0.09, 0.21 | 0.39, 0.24, 0.31 | ×1.08 to 1.10 / ×0.92 to 0.94 | 0.71 to 0.77 / 0.72 to 0.82 | 0.54, 0.37, 0.46 / 0.63, 0.39, 0.64 | 0.37, 0.19, 0.58 |
| 0.5 (×5) | 0.96 | −0.05, −0.04, −0.04 | 0.09, 0.05, 0.08 | ×1.25 to 1.34 / ×0.89 to 0.94 | 0.55 to 0.59 / 0.49 to 0.57 | 0.77, 0.77, 0.80 / 0.78, 0.82, 0.80 | 0.12, 0.22, 0.08 |
| 1.0 (×10) | 0.95 | −0.07, 0.02, −0.14 | 0.02, 0.02, 0.02 | ×1.37 to 1.89 / ×0.77 to 0.88 | 0.43 to 0.78 / 0.42 to 0.79 | 0.76, −0.85, −0.77 / 0.80, 0.42, 0.76 | 0.15, 0.87, 0.12 |

- **Not supported.** None of the three signs appears as the spacing grows: the latent skill does not rise, the rollout does not beat persistence by more than 0.01 at one snapshot at any spacing, and the model's separation shrinks where the true one grows.
- **The predictor contracts more as the step gets longer.** In one snapshot the true separation is multiplied by 1.02 to 1.03 at ×1 and by 1.37 to 1.89 at ×10, the model's by 0.94 to 0.97 and by 0.77 to 0.88. The growth rate falls from 0.25 to 0.53 at ×1 to about zero or below at ×5 and ×10. This is what a deterministic predictor that outputs the mean of the possible futures would do, since a longer step leaves more of the future undetermined; the runs are consistent with that reading and do not prove it.
- **The premise was partly wrong.** At ×1 the latent already moves by 0.25 to 0.28 of its spread in one snapshot: consecutive snapshots are not nearly identical in the latent. Whether the predictor predicts any of that change is not settled by this record (next point).
- **Two encoders, two answers.** The skill of the table (0.08 to 0.87, positive on every seed and spacing) compares the prediction with the next latent of the target encoder, which the loss uses, against a baseline that copies the present latent of the online encoder. Against the online encoder, whose latents every rollout starts from, it is negative at ×1 and ×2 (−1.07 to −0.07): the two encoders differ by 0.14 to 0.57 of the latent spread, as much as the latent moves in one snapshot. With a difference this large, a predictor that only maps the latents of one encoder onto those of the other, without any dynamics, would score above zero too, so the positive values do not show that the dynamics are predicted. A rollout also feeds the predictor its own outputs, which live near the target encoder's latents, while it was trained on the online encoder's. Whether this mismatch degrades the rollouts of every diagnostic here is not tested.
- **The growth rate of untrained weights is a property of the step, not of the flow.** It falls from 0.59 to 0.76 at ×1 to 0.02 at ×10, while their separation is multiplied by 1.00 in one snapshot at every spacing: a random residual map expands by a fixed amount per step, whatever time a step stands for.
- **Forecasts.** Over every diagnostic with a persistence R² above 0.1 and horizons of 1, 5 and 10 snapshots, the rollout beats persistence by more than 0.02 once (kinetic energy at 5 snapshots, ×5, seed 2).
- With ×5 the trained encoder reads kinetic energy as well as random weights (0.75 to 0.81 against 0.73 to 0.84) and the arrow-of-time probe reaches 88 to 98 %, but its mirrored control is at 72 to 78 %, so that accuracy is not read as irreversibility.
- One seed set and the reference model only. At ×10 the truth is fitted on 7 snapshots, and seed 1 is degenerate (encoder difference 0.57, kinetic energy R² of the rollout −0.85).

## Step 2: quasi-geostrophic world

Run record: [`results/qg/qg-stationary.json`](../results/qg/qg-stationary.json) (code commit `c222f3e`, profile `full`, seeds 0, 1, 2, CPU, 2 h 10 min of compute). Reproduce with:

```bash
uv run python -m weather_world_model.worlds.run_qg --profile full --amendment3 --out results/qg --checkpoints checkpoints
```

This is the rerun required by protocol amendment 5, on a statistically stationary flow; the hypotheses and criteria of amendments 2 and 3 are unchanged, and W-C carries the mirrored control of amendment 4. W-V needs a GPU and is not measured here. The earlier step-2 results, recorded while the flow was still spinning up, are kept at the end of this section under "Superseded results".

Setup: 80 independent runs of the two-layer QG model, split by run 56 / 12 / 12 (train / validation / test), 100 snapshots per run every 0.1 time units after a spin-up of 12 000 steps (60 time units), field = upper-layer eddy winds `u, v` (2 × 64 × 64), standardised per channel with training statistics. Per seed, the convolutional JEPA (channels 32-64-96-128, latent dimension 32, batch 64, 3 000 steps) is trained three times on the same data: with a one-step loss (k = 1), with an 8-step latent rollout loss (k = 8), and with a one-step loss and a stochastic predictor (noise vector of dimension 8, two-sample energy score). The same encoder with random weights is the W-P control. No model collapsed (final latent std 0.99 to 1.04 for the deterministic models, 0.70 to 0.85 for the stochastic one). Trained weights are saved outside Git.

**Stationarity check (amendment 5): passed.** Over the training runs, the mean kinetic energy is 0.935 in the first third of the snapshots and 0.965 in the last third, a relative difference of 3.2 % (tolerance 10 %). The long-run energy of the simulator from a cold start is in [`results/qg/qg-energy-long.json`](../results/qg/qg-energy-long.json): about 0.03 to 0.05 at t = 15, 0.36 to 0.45 at t = 20, 0.66 to 0.75 at t = 25, then a mean of 0.90 to 0.93 from t = 60 on (between 0.68 and 1.18), for two seeds.

| Hypothesis | Criterion | Truth or oracle | k = 1 | k = 8 | Random weights | Verdict |
|---|---|---|---|---|---|---|
| W-A, error growth (ε = 1e-3) | k = 8 growth rate within 30 % of truth and closer than k = 1 | 0.96 per time unit | 0.08 to 0.32 (relative error 0.67 to 0.92) | −0.07 to −0.01 (relative error 1.01 to 1.07) | n/a | **not supported** |
| W-A, error growth (ε = 1e-2, reported) | same | 0.93 | 0.09 to 0.28 | −0.08 to −0.02 | n/a | (not supported) |
| W-C, arrow of time, plain reversal | probe accuracy > 80 % | 88.6 % (true fields) | 68.9 to 86.4 % | 78.8 to 89.4 % | n/a | **not supported** |
| W-C, mirrored control (reported) | none | 49.2 % (true fields) | 53.8 to 57.6 % | 47.7 to 60.6 % | n/a | |
| W-P, kinetic energy | R² ≥ 0.7 and ≥ 0.1 above random | | −0.03 to 0.05 | −0.20 to 0.17 | −0.03 to 0.08 | fails |
| W-P, available potential energy | same | | 0.02 to 0.09 | 0.02 to 0.17 | −0.01 to 0.01 | fails |
| W-P, enstrophy | same | | −0.01 to 0.08 | −0.13 to 0.19 | −0.05 to 0.06 | fails |
| W-P, jet speed | same | | 0.23 to 0.32 | 0.23 to 0.26 | −0.03 to 0.11 | fails |
| W-P, max cyclonic vorticity | reported | | −0.08 to −0.06 | −0.09 to −0.06 | −0.15 to −0.07 | |
| W-P, max anticyclonic vorticity | reported | | −0.05 to −0.03 | −0.10 to −0.06 | −0.13 to −0.07 | |
| W-P, vortex count | reported | | −0.03 to 0.01 | 0.00 to 0.02 | −0.04 to −0.02 | |
| W-P overall | all four thresholded quantities pass | | | | | **not supported** |

Ranges are minimum to maximum over the three seeds; verdicts use the worst seed. The arrow-of-time probe is scored on 132 test clips, so one clip is 0.8 points. The mirrored control replaces the reversed clip by the reversed clip mirrored in x with the sign of v flipped (for latents: the fields are mirrored, then encoded), which keeps the direction of wave propagation.

**W-R, rollout readouts.** The W-P probes are applied to latents rolled out h snapshots by the predictor and scored against the simulator's true quantity at t + h (test runs); the control is persistence, the same probe on the latent of frame t. For the stochastic model the estimate is the mean of the probe outputs over 8 sampled rollouts. The criterion is on the gain (R² of the rollout minus R² of persistence, averaged over kinetic energy, available potential energy, enstrophy and jet speed) at h = 10: at least 0.05 for the k = 1 and the k = 8 model, on every seed.

| Mean gain over persistence (seeds 0, 1, 2) | h = 1 | h = 5 | h = 10 | Passes at h = 10 |
|---|---|---|---|---|
| k = 1 | 0.013, 0.012, −0.002 | −0.065, −0.034, −0.041 | −0.47, −0.27, −0.13 | no |
| k = 8 | −0.004, 0.006, −0.005 | −0.024, 0.012, −0.035 | −0.033, 0.021, −0.044 | no |
| stochastic (reported) | −0.002, 0.000, −0.003 | −0.030, −0.018, −0.072 | −0.13, −0.10, −0.22 | no threshold |

| R² at h = 10, rollout (persistence) | k = 1 | k = 8 | stochastic |
|---|---|---|---|
| kinetic energy | −1.01 to −0.13 (−0.04 to 0.08) | −0.08 to 0.11 (−0.18 to 0.15) | −0.55 to −0.17 (−0.03 to 0.00) |
| available potential energy | −0.20 to −0.01 (0.04 to 0.08) | 0.00 to 0.11 (0.00 to 0.15) | 0.01 to 0.06 (0.05 to 0.09) |
| enstrophy | −0.52 to −0.10 (−0.02 to 0.10) | −0.07 to 0.12 (−0.13 to 0.18) | −0.15 to −0.13 (0.02 to 0.08) |
| jet speed | −0.29 to 0.03 (0.08 to 0.15) | −0.03 to 0.14 (−0.02 to 0.14) | −0.17 to 0.07 (0.02 to 0.05) |

**W-R is not supported**: no model reaches the 0.05 gain at h = 10 on every seed; the best single value is 0.021 (k = 8, seed 1). Per-quantity values at h = 1 and h = 5, and the three unthresholded quantities, are in the record.

**W-S, stochastic predictor.** Sensitivity is the growth rate of the latent separation between rollouts from the clean and the perturbed start frame driven by the same noise sequence (ε = 1e-3, rule of diagnostic A); it decides W-S. Ensemble spread (8 rollouts from the same latent with independent noise, mean distance between pairs of members, same normalisation) is reported.

| Seed | Simulator twin divergence | Deterministic k = 1 | Stochastic sensitivity | Stochastic relative error |
|---|---|---|---|---|
| 0 | 0.96 | 0.32 | 0.023 | 0.98 |
| 1 | 0.96 | 0.15 | 0.033 | 0.97 |
| 2 | 0.96 | 0.08 | 0.041 | 0.96 |

Rates are per time unit. **W-S is not supported**: the stochastic rate is 2 to 4 % of the simulator's and lower than the deterministic one-step model's on every seed (0.02 to 0.06 at ε = 1e-2). Ensemble spread: fitted rate 1.2, 1.0 and 2.6 per time unit (on steps 1 to 9, 1 to 11 and 1 to 3 respectively, before the 0.3 ceiling), and 1.4, 1.4 and 2.6 times the saturation distance after 150 snapshots.

**Stochastic model on W-C and W-P (reported, no threshold).** Arrow-of-time probe: 56.8 %, 50.0 % and 75.8 % against plain reversal, 49.2 to 56.1 % under the mirrored control. Readouts on real frames (R²): kinetic energy −0.02 to 0.08, available potential energy 0.07 to 0.13, enstrophy 0.02 to 0.15, jet speed 0.06 to 0.31, vorticity extremes and vortex count between −0.05 and 0.01.

The record's code commit is the last commit of the branch before it was squash-merged; the same code is on `main`.

### What this says

- **The earlier positive results did not survive on a stationary flow.** On the spinning-up data, kinetic energy, available potential energy and enstrophy were read from the latents with R² 0.70 to 0.87, and the 8-step model beat persistence at one time unit. On stationary data, with the same code, configuration and seeds, those three readouts are near zero (−0.20 to 0.19) and no model beats persistence by more than 0.02. In the earlier data every sequence had energy rising with time, and even the random-weight encoder read the energies at 0.3 to 0.7; here it reads nothing. The earlier readable energies and the multi-step gain over persistence were therefore artefacts of the spin-up trend, not evidence that the models represent or predict these quantities.
- **No physical quantity passes W-P.** Only the jet speed is read above the random-weight encoder (0.23 to 0.32 against at most 0.11), far below the 0.7 threshold. Vorticity extremes and vortex count are not readable at all (R² at or below zero for trained and random encoders alike).
- **W-R says nothing about the dynamics here, because the probes read nothing to begin with.** Rollout and persistence both have R² around zero at h = 10; the one-step and the stochastic model are below persistence, the 8-step model is level with it. A comparison of forecasts needs a readout that works on real frames first.
- **The learned predictors still do not reproduce chaotic error growth.** The simulator's twin errors grow at 0.96 per time unit on the stationary flow (30 % of saturation after about 7.6 time units). The one-step model's latent separation grows at 0.08 to 0.32, the 8-step model's does not grow, and the stochastic model's, with the noise held fixed, grows at 0.02 to 0.04. This is the one finding of the earlier runs that holds unchanged, and it now holds on Lorenz-96 and on both QG datasets. The stochastic model's ensembles spread through the injected noise and end 1.4 to 2.6 times further apart than two unrelated real states.
- **The latents keep the direction of wave propagation, and the probe detects nothing else.** On true fields the probe reaches 88.6 % against plain reversal and 49.2 % under the mirrored control. The 8-step model follows (78.8 to 89.4 %, then 47.7 to 60.6 %), the one-step model less reliably (68.9 to 86.4 %), the stochastic model barely (50.0 to 75.8 %). W-C fails as written because the worst seed of each model is under 80 %; under the mirrored control every model is near chance, so nothing here shows that irreversibility is represented. This confirms, on stationary data and at the protocol's sizes, what the exploratory analysis of amendment 4 found.

### Superseded results (spinning-up flow)

> **Superseded (protocol amendment 5, 2026-11-27).** The results of this section, including the exploratory analysis at the end, were measured on sequences recorded while the simulated flow was still spinning up (kinetic energy rising throughout each sequence). They are kept for the record and are replaced by the rerun on a statistically stationary flow reported above. Do not rely on them.

The commands in this subsection are those used at the time. The runner now uses the longer spin-up and writes records under other names, so they no longer reproduce these records; each record's code commit does.

Run record: [`results/qg/qg-full.json`](../results/qg/qg-full.json) (code commit `e18950d`, profile `full`, seeds 0, 1, 2, CPU, 1 h 49 min wall time). Its `date` field, `2026-11-26T18:00:00+00:00`, is a round value that looks set by hand rather than written by the runner (the record was committed and its pull request #13 merged at 18:09 UTC the same day). Reproduce with:

```bash
uv run python -m weather_world_model.worlds.run_qg --profile full --out results/qg
```

Hypotheses W-A, W-C and W-P of protocol amendment 2. W-V needs a GPU and is not measured here; L-S (amendment 3) is reported in step 1 above; W-R and W-S (amendment 3) are reported in their own subsection below.

Setup: 80 independent runs of the two-layer QG model, split by run 56 / 12 / 12 (train / validation / test), 100 snapshots per run every 0.1 time units after a spin-up of 4 000 steps, field = upper-layer eddy winds `u, v` (2 × 64 × 64), standardised per channel with training statistics. Per seed, the convolutional JEPA (channels 32-64-96-128, latent dimension 32, batch 64, 3 000 steps) is trained with a one-step loss (k = 1) and with an 8-step latent rollout loss (k = 8) on the same data; the same encoder with random weights is the W-P control. No model collapsed (final latent std 0.98 to 1.04).

| Hypothesis | Criterion | Truth or oracle | k = 1 | k = 8 | Random weights | Verdict |
|---|---|---|---|---|---|---|
| W-A, error growth (ε = 1e-3) | k = 8 growth rate within 30 % of truth and closer than k = 1 | 0.71 per time unit | 0.20 to 0.26 (relative error 0.64 to 0.72) | −0.06 to 0.004 (relative error 0.99 to 1.09) | n/a | **not supported** |
| W-A, error growth (ε = 1e-2, reported) | same | 0.67 | 0.19 to 0.28 | −0.03 to −0.02 | n/a | (not supported) |
| W-C, arrow of time | probe accuracy > 80 % | 76.5 % (true fields) | 75.8 to 77.3 % | 75.0 to 78.8 % | n/a | **not supported** |
| W-P, kinetic energy | R² ≥ 0.7 and ≥ 0.1 above random | | 0.70 to 0.74 | 0.73 to 0.80 | 0.31 to 0.61 | k = 1 fails (margin), k = 8 passes |
| W-P, available potential energy | same | | 0.76 to 0.79 | 0.76 to 0.79 | 0.35 to 0.59 | passes |
| W-P, enstrophy | same | | 0.81 to 0.85 | 0.82 to 0.87 | 0.39 to 0.70 | passes |
| W-P, jet speed | same | | 0.34 to 0.53 | 0.39 to 0.46 | 0.32 to 0.54 | fails |
| W-P, max cyclonic vorticity | reported | | 0.69 to 0.73 | 0.67 to 0.73 | 0.37 to 0.62 | |
| W-P, max anticyclonic vorticity | reported | | 0.63 to 0.73 | 0.72 to 0.75 | 0.43 to 0.61 | |
| W-P, vortex count | reported | | 0.20 to 0.21 | 0.20 to 0.23 | 0.07 to 0.15 | |
| W-P overall | all four thresholded quantities pass | | | | | **not supported** |

Ranges are minimum to maximum over the three seeds; verdicts use the worst seed.

#### What this says

- **Multi-step training does not restore chaotic error growth; it makes it worse.** The simulator's twin errors grow at about 0.7 per time unit and reach 30 % of saturation after about 10 time units. The one-step model's latent separation grows at less than a third of that rate, and the 8-step model's separation does not grow at all (rates around zero, normalised separation below 0.001 after 15 time units). Neither latent curve reaches the 0.3 ceiling within the 150 steps, so their rates are fitted over the whole rollout. This repeats the Lorenz-96 finding: the learned predictors are contractive, and a rollout loss pushes them further towards smooth, non-diverging forecasts.
- **The arrow of time is not readable at the 80 % level, but neither is it from the true fields.** The probe on the true wind fields (same PCA to 8 dimensions, same clips of 16 snapshots) reaches 76.5 %, and both models match it (75 to 79 %). The latents keep the time asymmetry that this probe can see in the data; the criterion fails because the probe itself tops out below 80 % on this world, not because the encoder loses information.
- **Energies and enstrophy are linearly readable; the jet is not.** Kinetic energy, available potential energy and enstrophy are read with R² 0.70 to 0.87, well above the random-weight encoder (which already reaches 0.3 to 0.7, since a random convolutional net keeps much of the field's amplitude). The one-step model misses the kinetic-energy margin on one seed. Maximum zonal-mean jet speed is no better than random (about 0.4), so W-P fails for both models. Vortex count is barely readable (0.2).

#### Rollout readouts and stochastic predictor (hypotheses W-R and W-S, protocol amendment 3)

Run record: [`results/qg/qg-amendment3.json`](../results/qg/qg-amendment3.json) (code commit `311fafc`, profile `full`, seeds 0, 1, 2, CPU, 2 h 29 min of compute). Reproduce with:

```bash
uv run python -m weather_world_model.worlds.run_qg --profile full --amendment3 --out results/qg --checkpoints checkpoints
```

Same data and setup as above. Per seed, the k = 1 and k = 8 models are retrained with the same configuration and seed as in the first run (their W-A and W-P values in this record are identical to the first record, value for value), and a third model is added: the one-step model with a stochastic predictor (noise vector of dimension 8, two-sample energy score). Trained weights are saved outside Git. No model collapsed (stochastic model: final latent std 0.81 to 0.89).

**W-R, rollout readouts.** The W-P probes, fitted on latents of real frames, are applied to latents rolled out h snapshots by the predictor and scored against the simulator's true quantity at t + h (test runs). The control is persistence: the same probe on the latent of frame t. For the stochastic model the estimate is the mean of the probe outputs over 8 sampled rollouts. The criterion is on the gain, R² of the rollout minus R² of persistence, averaged over kinetic energy, available potential energy, enstrophy and jet speed, at h = 10 (one time unit): at least 0.05 for the k = 1 and the k = 8 model, on every seed.

| Mean gain over persistence (seeds 0, 1, 2) | h = 1 | h = 5 | h = 10 | Passes at h = 10 |
|---|---|---|---|---|
| k = 1 | 0.003, −0.013, 0.010 | −0.03, −0.35, −0.17 | −0.20, −1.57, −0.84 | no |
| k = 8 | −0.007, −0.003, −0.002 | −0.023, −0.004, 0.014 | 0.0495, 0.047, 0.101 | no (one seed of three) |
| stochastic (reported) | −0.003, −0.002, 0.012 | −0.23, −0.08, 0.04 | −1.18, −0.34, 0.08 | no threshold |

| R² at h = 10, rollout (persistence) | k = 1 | k = 8 | stochastic |
|---|---|---|---|
| kinetic energy | −0.62 to 0.51 (0.40 to 0.53) | 0.57 to 0.64 (0.53 to 0.58) | −0.43 to 0.52 (0.29 to 0.39) |
| available potential energy | −0.43 to 0.36 (0.52 to 0.60) | 0.59 to 0.64 (0.53 to 0.60) | 0.32 to 0.62 (0.51 to 0.54) |
| enstrophy | 0.08 to 0.67 (0.61 to 0.71) | 0.72 to 0.79 (0.64 to 0.70) | 0.34 to 0.68 (0.56 to 0.61) |
| jet speed | −3.93 to −0.57 (0.05 to 0.12) | 0.13 to 0.28 (0.11 to 0.16) | −3.64 to −0.02 (−0.05 to 0.13) |
| max cyclonic vorticity (reported) | −0.20 to 0.30 (0.54 to 0.58) | 0.62 to 0.67 (0.51 to 0.54) | 0.37 to 0.59 (0.50 to 0.61) |
| max anticyclonic vorticity (reported) | −2.40 to 0.04 (0.50 to 0.63) | 0.68 to 0.72 (0.58 to 0.64) | 0.49 to 0.59 (0.57 to 0.59) |
| vortex count (reported) | −0.29 to 0.00 (0.04 to 0.07) | 0.11 to 0.15 (0.09 to 0.12) | −0.25 to 0.09 (0.06 to 0.12) |

Ranges are minimum to maximum over the three seeds, each model against the persistence of its own encoder. Per-quantity values at h = 1 and h = 5 are in the record. **W-R is not supported**: the one-step model is far below persistence at h = 10 on every seed, and the 8-step model reaches the 0.05 gain on one seed only (0.0495 and 0.047 on the other two).

**W-S, stochastic predictor.** Sensitivity is the growth rate of the latent separation between rollouts from the clean and the perturbed start frame driven by the same noise sequence (ε = 1e-3, rule of diagnostic A); it decides W-S. Ensemble spread (8 rollouts from the same latent with independent noise, mean distance between pairs of members, same normalisation) is reported.

| Seed | Simulator twin divergence | Deterministic k = 1 | Stochastic sensitivity | Stochastic relative error |
|---|---|---|---|---|
| 0 | 0.71 | 0.20 | 0.12 | 0.83 |
| 1 | 0.71 | 0.23 | 0.08 | 0.89 |
| 2 | 0.71 | 0.26 | −0.004 | 1.01 |

Rates are per time unit. **W-S is not supported**: the criterion asks for a sensitivity growth rate within 30 % of the simulator's and closer to it than the deterministic one-step model; the stochastic rate is lower than the deterministic one on every seed (0.04 to 0.07 at ε = 1e-2). Ensemble spread, as a fraction of the saturation distance: 0.27 to 0.29 after 3 snapshots, 0.39 to 0.46 after 7, 0.77 to 1.13 after 50, and 1.8 to 3.9 after 150. The spread passes the 0.3 ceiling after about 3 snapshots, so its fitted rate (2.3 to 2.8 per time unit) rests on steps 1 to 3 and is not an exponential growth rate.

**Stochastic model on W-C and W-P (reported, no threshold).** Arrow-of-time probe: 76.5 %, 87.9 % and 78.0 % (true fields 76.5 %, deterministic models 75 to 79 %). As established by the exploratory analysis below (protocol amendment 4), this probe reads the direction of wave propagation, not irreversibility; the mirrored control of amendment 4 was not part of this run. Readouts on real frames (R²): kinetic energy 0.64 to 0.68, available potential energy 0.72 to 0.77, enstrophy 0.76 to 0.82, jet speed 0.37 to 0.42, maximum cyclonic vorticity 0.68 to 0.71, maximum anticyclonic vorticity 0.69 to 0.72, vortex count 0.20 to 0.22: slightly below the deterministic one-step model on kinetic energy and enstrophy, similar elsewhere.

The record's code commit is the last commit of the branch before it was squash-merged. The run was started one commit earlier (`595c191`); the only change in between is the form of the W-R pass test (`all(...)` instead of `min(...)`), which gives the same verdict on these values.

##### What this says

- **The one-step predictor does not carry the physics forward.** After one step its rollout reads as well as persistence, which only says that one step changes little. After 10 steps its readouts are much worse than assuming nothing changes, with negative R² on several quantities and seeds: iterating the predictor takes the latent to places where the probes no longer mean anything.
- **The 8-step predictor does slightly better than "no change", not enough for the criterion.** At h = 10 its mean gain over persistence on the four criterion quantities is positive on every seed (0.05 to 0.10), and it is ahead on every quantity except jet speed on one seed (−0.008). Two seeds fall just under the 0.05 threshold (by 0.0005 and 0.003), so W-R fails as written. The honest reading is a small, consistent gain: this predictor moves energies and enstrophy in the right direction over one time unit, while being the model whose error growth is furthest from the truth (W-A).
- **Noise does not restore sensitivity to initial conditions on the QG world either.** With the noise held fixed, the stochastic model's latent separation grows at 0.12, 0.08 and −0.004 per time unit, against 0.71 for the simulator and 0.20 to 0.26 for the deterministic one-step model. As on Lorenz-96, the stochastic predictor is at least as contractive as the deterministic one.
- **Its ensembles spread, and then keep spreading past the data.** Members started from the same state are about 0.3 of the saturation distance apart after 3 snapshots, and 1.8 to 3.9 times the saturation distance apart after 150: further from each other than two unrelated real states. The diversity comes from the noise injected at each step and accumulates without bound, instead of growing from the initial error and saturating as in the simulator. Its mean rollout readouts are unstable across seeds at h = 10 (gain −1.18 to 0.08).
- **Taken together:** none of the three training variants (one-step, 8-step, stochastic) reproduces the simulator's error growth, and only the 8-step model shows any evidence of predicting physical quantities beyond persistence, by a small margin.

#### Exploratory: what the arrow-of-time probe detects (protocol amendment 4)

Not a protocol result. Record: [`results/exploratory/arrow-probe-qg.json`](../results/exploratory/arrow-probe-qg.json) (code commit `a00bd99`, true fields only, 120 new runs of 256 snapshots, 84 training and 36 test runs). Reproduce with `uv run python scripts/explore_arrow_probe.py --out results/exploratory`.

| PCA components, clip length | Test clips | Plain reversal | Reversal + x-mirror |
|---|---|---|---|
| 8, 16 | 1 116 | 89.7 % | 49.0 % |
| 8, 64 | 252 | 93.4 % | 51.5 % |
| 32, 16 | 1 116 | 98.7 % | 47.0 % |
| 32, 64 | 252 | 100 % | 45.8 % |

- **The probe reads the direction of wave propagation, not irreversibility.** Keeping more components or longer clips lifts it from 90 % to 100 % against plain reversal, but it is at chance (43 to 55 % across the 16 settings of the record) once the reversed clip is mirrored in x (with v changing sign), which keeps the direction in which waves travel. The W-C numbers above therefore say that the latents keep the propagation direction, and nothing about irreversibility.
- **The first run's 76.5 % ceiling is not explained.** With the protocol's sizes (56 training runs, 100 snapshots, 132 test clips) this analysis gives 86.9 % on true fields. The difference with the first run is to be traced (protocol amendment 4).
- A diagnostic aimed at true irreversibility is to be defined in a later amendment.

### Rerun without encoder normalisation (amendment 6)

Run record: [`results/qg/qg-stationary-nonorm.json`](../results/qg/qg-stationary-nonorm.json) (code commit `bfa52fa`, profile `full`, `conv_norm: "none"`, seeds 0, 1, 2, CPU, 2 h 21 min of compute, stationarity check passed). Same data and protocol as above; only the encoder normalisation changes. Values are the minimum to maximum over the three seeds.

| Hypothesis | Result | Supported |
|---|---|---|
| W-A, growth rate (truth 0.96) | k1 0.28 to 0.44; k8 −0.12 to 0.00 | no |
| W-C, arrow of time, plain / mirrored | k1 62 to 74 % / 48 to 52 %; k8 63 to 82 % / 52 to 59 % | no |
| W-P, kinetic energy R², trained / random encoder | k1 0.20 to 0.46; k8 0.40 to 0.66 / 0.70 to 0.83 | no |
| W-P, enstrophy R², trained / random encoder | k1 0.28 to 0.49; k8 0.38 to 0.67 / 0.66 to 0.80 | no |
| W-R, mean gain over persistence at h=10 | k1 −4.1 to −0.73; k8 −0.20 to −0.07 | no |
| W-S, stochastic sensitivity | stochastic model collapsed (see below) | no |

- **Without normalisation, energies become readable, but the trained encoders read them worse than random weights.** This confirms on three seeds the exploratory result below: JEPA training discards part of the amplitude information. The multi-step model (k8) keeps more of it than the one-step model.
- **The stochastic model collapsed on all three seeds** (latent standard deviation below the 1e-2 threshold, loss flat near 0.99). Its readouts (`stochastic_reported` in the record, for example kinetic energy R² 0.76 to 0.87) are therefore not interpreted, and W-S is not tested in this configuration. The deterministic k1 and k8 models did not collapse.
- The arrow-of-time probe again falls to chance on the mirrored control: it reads the propagation direction, not irreversibility.

### Frozen V-JEPA 2 on the QG world (W-V)

Run record: [`results/qg/qg-vjepa2.json`](../results/qg/qg-vjepa2.json) (code commit `e760675`, install mode `git`, model `facebook/vjepa2-vitl-fpc64-256` at a pinned revision, Kaggle Tesla T4, 35 min). Same data seed and splits as the small-JEPA records (`data_check`); the simulation ran on another CPU, so snapshots differ with the same statistics (kinetic energy over the first third 0.928 against 0.935). Frozen encoder, no predictor; W-C probe over three probe seeds.

| Readout | Small JEPA k8, no normalisation | V-JEPA 2, pretrained | V-JEPA 2, random weights |
|---|---|---|---|
| Kinetic energy R² | 0.40 to 0.66 | 0.81 | 0.99 |
| Enstrophy R² | 0.38 to 0.67 | 0.78 | 0.96 |
| Available potential energy R² | 0.21 to 0.50 | 0.46 | 0.71 |
| Jet speed R² | 0.26 to 0.33 | 0.49 | 0.54 |
| Arrow of time, plain reversal | 63 to 82 % | 100 % | not measured |
| Arrow of time, mirrored control | 52 to 59 % | 98 to 100 % | not measured |

- **W-V is supported** against the record without normalisation: V-JEPA 2 exceeds the best small JEPA by 0.27 in W-C accuracy and 0.20 in mean R² over the four thresholded quantities (criterion: both margins at least 0.05). Against the GroupNorm record the record holds the comparison with a null verdict, as amendment 6 requires.
- **Pretraining loses amplitude information here too.** The same architecture with random weights reads every energy better than the pretrained model (kinetic energy 0.99 against 0.81), as the small JEPAs did against their random encoders.
- **The arrow-of-time probe stays near 100 % on the mirrored control,** unlike every small JEPA. The symmetry controls below show that this comes from the encoder seeing mirrored images, not from the time direction.

### Exploratory: arrow-of-time symmetry controls for V-JEPA 2

Not a protocol result. Record: [`results/exploratory/arrow-symmetry-vjepa2.json`](../results/exploratory/arrow-symmetry-vjepa2.json) (code commit `1ec0f61`, same data as the W-V record, Kaggle Tesla T4, 1 h 28 min). Clip-level logistic probe, test accuracy for three probe seeds; chance is 50 %. Reproduce with `notebooks/arrow_symmetry_kaggle.ipynb` (docs/KAGGLE.md).

| Probe | Classes | V-JEPA 2, pretrained | V-JEPA 2, random weights |
|---|---|---|---|
| Plain | forward / reversed | 100 % | 44 to 49 % |
| Mirrored control (W-C) | forward / reversed and mirrored | 98 to 100 % | 92 to 96 % |
| Mirror only | forward / mirrored, time unchanged | 100 % | 94 to 95 % |
| Random symmetries | forward / reversed, each clip of both classes rotated or reflected at random | 80 to 88 % | 42 to 52 % |
| Random symmetries, frozen clips | first / last snapshot repeated, same transformations | 42 to 46 % | 45 to 55 % |

- **The mirrored-control result is an artefact.** Both encoders tell a mirrored clip from a plain one with time unchanged (94 to 100 %), and the random-weight encoder, which reads no time direction at all (44 to 49 % on plain reversal), still scores 92 to 96 % on the mirrored control.
- **A time-direction signal remains once spatial cues are removed.** With every clip of both classes turned by an independent random rotation or reflection (wind vector included), the pretrained encoder reads the time direction at 80 to 88 %, the random-weight encoder is at chance, and frozen clips are at chance, so the signal is in the motion and comes from pretraining.
- **It is not shown to be irreversibility.** Random symmetries remove the absolute orientation but keep how the flow moves relative to its own structure (for example waves travelling against the jet). A reversible flow rendered the same way would be the control that separates the two; it is run below (amendment 8).

### Exploratory: reversible and damped wave controls (amendment 8)

Not a protocol result. Record: [`results/exploratory/arrow-symmetry-vjepa2-waves-damped_waves.json`](../results/exploratory/arrow-symmetry-vjepa2-waves-damped_waves.json) (code commit `c81fb08`, Kaggle Tesla T4, 2 h 38 min). Same rendering, clips and probes as above, on free linear Rossby waves (reversible) and on the same waves damped by `exp(-0.2 t)`. Criteria fixed in amendment 8 before the run.

| Probe | Reversible waves, pretrained | Reversible waves, random weights | Damped waves, pretrained | Damped waves, random weights |
|---|---|---|---|---|
| Plain | 100 % | 42 to 50 % | 100 % | 97 to 98 % |
| Mirrored control | 55 to 67 % | 44 to 50 % | 100 % | 94 to 96 % |
| Mirror only | 98 to 100 % | 46 to 51 % | 100 % | 54 to 58 % |
| Random symmetries | **45 to 53 %** | 45 to 58 % | **99 %** | 94 to 97 % |
| Random symmetries, frozen clips | 51 to 52 % | 47 to 55 % | 52 to 58 % | 50 to 58 % |

- **The pipeline is clean** (criterion: every probe seed at most 55 % on reversible waves under random symmetries): 45 to 53 %. No artefact of the rendering or the probes appears on these reversible waves.
- **The encoder detects dissipation** (criterion: at least 60 % on damped waves): 99 %. So does the random-weight encoder (94 to 97 %): a decaying amplitude is easy to read.
- **Reading of the QG result.** Both criteria hold, so the 80 to 88 % of the pretrained encoder on the QG flow under random symmetries is compatible with reading irreversibility, as amendment 8 states. It is not a simple amplitude trend: the QG flow is stationary, and the random-weight encoder, which reads damping at 94 to 97 %, is at chance on the QG flow.
- On plain reversal both pretrained results are 100 %: the propagation direction of the waves is readable, as expected for Rossby waves.


### Exploratory: why energies are not readable on the stationary flow

Not a protocol result. Record: [`results/exploratory/energy-readout-qg.json`](../results/exploratory/energy-readout-qg.json) (code commit `67529ff`, stationary data of the full profile, W-P ridge probes, test R²). Reproduce with `uv run python scripts/explore_energy_readout.py --out results/exploratory`.

| Features given to the probe | Kinetic energy | Enstrophy | Jet speed |
|---|---|---|---|
| Mean of squares of the fields, per channel (no model) | 0.99 | 0.95 | 0.40 |
| First 32 PCA components of the fields (no model) | −0.15 | −0.09 | −0.18 |
| Encoder with GroupNorm, random weights (2 seeds) | −0.03 to −0.02 | −0.05 to 0.00 | 0.04 to 0.11 |
| Encoder with GroupNorm, one-step JEPA (2 seeds) | −0.03 to 0.05 | −0.01 to 0.08 | 0.24 to 0.32 |
| Encoder without normalisation, random weights (2 seeds) | 0.70 to 0.83 | 0.72 to 0.80 | 0.23 to 0.24 |
| Encoder without normalisation, one-step JEPA (2 seeds) | 0.20 to 0.46 | 0.28 to 0.49 | 0.12 to 0.22 |

- **The GroupNorm layers erase the field amplitude.** With them, even a random encoder gives R² near zero for energy and enstrophy; without them, the same random encoder reads both at 0.70 to 0.83. Energy is a quadratic quantity: a linear probe on the fields (PCA) cannot read it, while a nonlinear encoder that keeps the amplitude can.
- **JEPA training then discards part of what remains.** Without normalisation, the trained encoders read energy worse than the untrained ones (0.20 to 0.46 against 0.70 to 0.83), on both seeds, without collapse (latent std 0.90 to 0.94). Predicting the next latent does not reward keeping the overall amplitude of a stationary flow.
- **Jet speed is the one quantity that training improves** with GroupNorm (0.24 to 0.32 against 0.04 to 0.11 at random).
- Two seeds and one training length; any change to the models of the protocol goes through an amendment first.
