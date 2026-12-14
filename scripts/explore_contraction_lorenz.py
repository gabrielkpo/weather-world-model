"""Exploratory analysis: can a training change make the small JEPA keep Lorenz-96's chaos?

Not a protocol result. On Lorenz-96 the one-step JEPA's latent dynamics contract (growth rate
about 0 against a leading Lyapunov exponent of about 1.7) and the stochastic predictor of
amendment 3 contracts more. This script trains variants on the calibration data and measures the
same growth rate (diagnostic A), with the same windows and fits:

- ``det_k1``, ``stoch_k1``: the calibration models (references);
- ``det_k1_strong_reg``, ``stoch_k1_strong_reg``: variance and covariance terms ten times
  stronger, also applied to the predicted latents (against collapse and information loss);
- ``stoch_k8``: stochastic predictor trained with the energy score over 8-step rollouts, so a
  rollout is not penalised for diverging as long as its spread covers the truth;
- ``stoch_state_k1``, ``stoch_state_k8``: the noise perturbs the latent state before the
  deterministic dynamics, ``z' = z + W eps``, ``z_next = z' + f(z')``, so spread can only come
  from the dynamics;
- ``det_k1_forcing``: the deterministic model trained on trajectories with forcing 6 to 10
  (the regime changes between trajectories), measured at forcing 8; a ridge probe reads the
  forcing from the latents.

Stochastic models are measured by their sensitivity (twin rollouts sharing one noise sequence)
and by their ensemble spread, as in the calibration.

Run: ``uv run python scripts/explore_contraction_lorenz.py --out results/exploratory``.
"""

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from weather_world_model.calibration.lorenz96 import (
    leading_lyapunov_lorenz96,
    simulate_lorenz96_batch,
)
from weather_world_model.calibration.run import PROFILES, SAMPLE_DT
from weather_world_model.diagnostics.predictability import (
    ENSEMBLE_MEMBERS,
    ensemble_spread_curve,
    growth_fit,
    saturation_distance,
    separation_curve,
)
from weather_world_model.jepa import (
    NOISE_DIM,
    JEPAConfig,
    SequenceJEPA,
    _covariance_loss,
    _mlp,
    _variance_loss,
    energy_score,
    latent_rollout,
    mean_latent_std,
    standardised_encoder,
)
from weather_world_model.records import array_sha256, provenance
from weather_world_model.seeding import seed_everything

FloatArray = NDArray[np.float64]
FORCINGS = (6.0, 7.0, 8.0, 9.0, 10.0)


@dataclass(frozen=True)
class Variant:
    """One training variant."""

    stochastic: bool = False
    noise: str = "output"  # "output": noise is a predictor input; "state": it perturbs z
    k: int = 1  # rollout steps of the training loss
    var_weight: float = 1.0
    cov_weight: float = 0.04
    reg_on_predictions: bool = False
    varied_forcing: bool = False
    latent_dim: int = 32
    steps_factor: int = 1  # training steps = profile.train_steps * steps_factor
    # Long-term statistics loss (exploratory, after Jiang et al. 2023): latents rolled out
    # stat_horizon steps are compared with target latents of real windows of the same length,
    # by an RBF maximum mean discrepancy ("mmd") or by their temporal power spectra ("spectrum").
    stat_kind: str = "none"
    stat_weight: float = 0.0
    stat_horizon: int = 32


VARIANTS: dict[str, Variant] = {
    "det_k1": Variant(),
    "stoch_k1": Variant(stochastic=True),
    "det_k1_strong_reg": Variant(var_weight=10.0, cov_weight=0.4, reg_on_predictions=True),
    "stoch_k1_strong_reg": Variant(
        stochastic=True, var_weight=10.0, cov_weight=0.4, reg_on_predictions=True
    ),
    "stoch_k8": Variant(stochastic=True, k=8),
    "stoch_state_k1": Variant(stochastic=True, noise="state"),
    "stoch_state_k8": Variant(stochastic=True, noise="state", k=8),
    "det_k1_forcing": Variant(varied_forcing=True),
}


# Sweep of the regularisation strength and combinations with the other levers.
SWEEP: dict[str, Variant] = {
    **{
        f"det_k1_reg{w:g}{'_pred' if pred else ''}": Variant(
            var_weight=w, cov_weight=0.04 * w, reg_on_predictions=pred
        )
        for w in (3.0, 10.0, 30.0, 100.0)
        for pred in (False, True)
    },
    "det_k8_reg10_pred": Variant(k=8, var_weight=10.0, cov_weight=0.4, reg_on_predictions=True),
    "det_k1_reg10_pred_forcing": Variant(
        var_weight=10.0, cov_weight=0.4, reg_on_predictions=True, varied_forcing=True
    ),
    "det_k1_reg10_pred_dim64": Variant(
        var_weight=10.0, cov_weight=0.4, reg_on_predictions=True, latent_dim=64
    ),
    "det_k1_reg10_dim64": Variant(var_weight=10.0, cov_weight=0.4, latent_dim=64),
    "det_k1_reg100_dim64": Variant(var_weight=100.0, cov_weight=4.0, latent_dim=64),
    "det_k1_reg10_pred_long": Variant(
        var_weight=10.0, cov_weight=0.4, reg_on_predictions=True, steps_factor=4
    ),
}
STATS: dict[str, Variant] = {
    f"det_k1{base}_{kind}": Variant(stat_kind=kind, stat_weight=1.0, **kw)  # type: ignore[arg-type]
    for kind in ("mmd", "spectrum")
    for base, kw in (
        ("", {}),
        ("_reg100_dim64", {"var_weight": 100.0, "cov_weight": 4.0, "latent_dim": 64}),
    )
}
ALL_VARIANTS = {**VARIANTS, **SWEEP, **STATS}
# Amendment 10: the setting chosen on seeds 0-2, rerun unchanged on seeds never used.
CONFIRM_VARIANT = "det_k1_reg100_dim64"
CONFIRM_SEEDS = (3, 4, 5)
CONFIRM_TOLERANCE = 0.3


def _mmd(x: Tensor, y: Tensor) -> Tensor:
    """Biased RBF maximum mean discrepancy, bandwidth from the median pairwise distance."""
    xy = torch.cat([x, y])
    d2 = torch.cdist(xy, xy).pow(2)
    bw = d2.detach().median().clamp_min(1e-6)
    k = torch.exp(-d2 / bw)
    n = x.shape[0]
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


class VariantJEPA(SequenceJEPA):
    """:class:`SequenceJEPA` with the losses and noise placement of a :class:`Variant`."""

    def __init__(self, config: JEPAConfig, variant: Variant) -> None:
        super().__init__(config)
        self.variant = variant
        if variant.stochastic and variant.noise == "state":
            self.predictor = _mlp(config.latent_dim, config.hidden_dim, config.latent_dim)
            self.noise_in = nn.Linear(config.noise_dim, config.latent_dim, bias=False)

    def _step(self, z: Tensor, noise: Tensor | None) -> Tensor:
        if self.variant.stochastic and self.variant.noise == "state":
            if noise is None:
                raise ValueError("a stochastic predictor needs a noise tensor")
            z = z + self.noise_in(noise.to(z))
            out: Tensor = z + self.predictor(z)
            return out
        return super()._step(z, noise)

    def _regulariser(self, z: Tensor) -> Tensor:
        v = self.variant
        return v.var_weight * _variance_loss(z) + v.cov_weight * _covariance_loss(z)

    def stat_loss(self, long: Tensor) -> Tensor:
        """Long-term statistics term on real windows ``long`` of shape ``(B, H + 1, D)``."""
        h = long.shape[1] - 1
        with torch.no_grad():
            real = self.target_encoder(long)  # (B, H + 1, d)
        p = self.encoder(long[:, 0])
        steps = [p]
        for _ in range(h):
            p = self._step(p, None)
            steps.append(p)
        model = torch.stack(steps, dim=1)
        if self.variant.stat_kind == "mmd":
            return _mmd(model[:, h // 2 :].flatten(0, 1), real[:, h // 2 :].flatten(0, 1))
        if self.variant.stat_kind == "spectrum":
            pm = torch.fft.rfft(model - model.mean(1, keepdim=True), dim=1).abs().pow(2).mean(0)
            pr = torch.fft.rfft(real - real.mean(1, keepdim=True), dim=1).abs().pow(2).mean(0)
            return (torch.log1p(pm) - torch.log1p(pr)).pow(2).mean()
        raise ValueError(f"unknown stat_kind {self.variant.stat_kind!r}")

    def variant_loss(self, window: Tensor) -> tuple[Tensor, Tensor]:
        k = window.shape[1] - 1
        z = self.encoder(window[:, 0])
        with torch.no_grad():
            targets = self.target_encoder(window[:, 1:])
        total = self._regulariser(z)
        p1 = p2 = z
        for j in range(k):
            if self.variant.stochastic:
                p1 = self._step(p1, self._draw(p1, None))
                p2 = self._step(p2, self._draw(p2, None))
                total = total + energy_score(p1, p2, targets[:, j]) / k
            else:
                p1 = self._step(p1, None)
                total = total + nn.functional.l1_loss(p1, targets[:, j]) / k
            if self.variant.reg_on_predictions:
                total = total + self._regulariser(p1) / k
        return total, z


def train_variant(
    sequences: FloatArray, variant: Variant, *, n_steps: int, seed: int
) -> tuple[VariantJEPA, list[float]]:
    """As :func:`weather_world_model.jepa.train_jepa`, with the variant's loss."""
    cfg = JEPAConfig(
        input_dim=sequences.shape[2],
        latent_dim=variant.latent_dim,
        noise_dim=NOISE_DIM if variant.stochastic else 0,
    )
    rng = seed_everything(seed)
    data = torch.as_tensor(sequences, dtype=torch.float32)
    k = variant.k
    per_seq = data.shape[1] - k
    n_windows = data.shape[0] * per_seq
    offsets = torch.arange(k + 1)
    model = VariantJEPA(cfg, variant)
    params = [p for n, p in model.named_parameters() if not n.startswith("target_encoder")]
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    stds: list[float] = []
    model.train()
    for step in range(n_steps):
        idx = torch.as_tensor(rng.integers(0, n_windows, size=min(cfg.batch_size, n_windows)))
        seq, start = idx // per_seq, idx % per_seq
        loss, z = model.variant_loss(data[seq[:, None], start[:, None] + offsets])
        if variant.stat_weight:
            h = variant.stat_horizon
            n_long = data.shape[1] - h
            idx2 = torch.as_tensor(rng.integers(0, data.shape[0] * n_long, size=cfg.batch_size))
            s2, t2 = idx2 // n_long, idx2 % n_long
            long = data[s2[:, None], t2[:, None] + torch.arange(h + 1)]
            loss = loss + variant.stat_weight * model.stat_loss(long)
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        model.update_target()
        if step % 100 == 0 or step == n_steps - 1:
            stds.append(mean_latent_std(z))
    return model, stds


def ridge_r2(x_tr: FloatArray, y_tr: FloatArray, x_te: FloatArray, y_te: FloatArray) -> float:
    """Test R² of a ridge regression (alpha 1e-3, standardised inputs)."""
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-8
    a, b = (x_tr - mu) / sd, (x_te - mu) / sd
    a1 = np.hstack([a, np.ones((len(a), 1))])
    w = np.linalg.solve(a1.T @ a1 + 1e-3 * np.eye(a1.shape[1]), a1.T @ y_tr)
    pred = np.hstack([b, np.ones((len(b), 1))]) @ w
    return float(1 - ((pred - y_te) ** 2).sum() / ((y_te - y_te.mean()) ** 2).sum())


CONTROL_HORIZONS = (1, 2, 5, 10)


def combined_sha256(hashes: list[str]) -> str:
    """One hash for a record whose seeds draw their own data: SHA-256 of the sorted, distinct
    per-run ``data_sha256`` values concatenated."""
    return hashlib.sha256("".join(sorted(set(hashes))).encode()).hexdigest()


def ridge_fit(x: FloatArray, y: FloatArray, alpha: float = 1e-3) -> FloatArray:
    """Ridge weights with a bias row, inputs as given; ``x @ w[:-1] + w[-1]`` predicts ``y``."""
    a1 = np.hstack([x, np.ones((len(x), 1))])
    return np.asarray(np.linalg.solve(a1.T @ a1 + alpha * np.eye(a1.shape[1]), a1.T @ y))


def controls(
    model: VariantJEPA,
    encode: Any,
    train: FloatArray,
    mean: float,
    std: float,
    seed: int,
) -> dict[str, Any]:
    """Checks that a growth rate comes from the dynamics of the true state (deterministic only).

    - ``state_r2``: a ridge probe from latent to the standardised Lorenz-96 state, fitted on
      training frames, tested on new trajectories (how much of the state the latent keeps);
    - ``forecast_skill``: the latent is rolled out ``h`` steps and read through that probe;
      skill = 1 - MSE / MSE of persistence (copying the initial state), per horizon ``h``,
      with the skill of the true latent at ``h`` read through the same probe as a ceiling;
    - ``probed_growth_rate``: diagnostic A on the probed states (twin rollouts read through the
      probe), i.e. whether the separation grows in directions of the true state.
    """
    rng = np.random.default_rng([seed, 7])
    frames_tr = train[:, ::5].reshape(-1, train.shape[2])
    z_tr = encode(frames_tr)
    w = ridge_fit(z_tr, (frames_tr - mean) / std)

    def probe(z: FloatArray) -> FloatArray:
        return np.asarray(z @ w[:-1] + w[-1], dtype=np.float64)

    test = simulate_lorenz96_batch(64, max(CONTROL_HORIZONS) + 1, rng=rng)
    x_std = (test - mean) / std
    z0 = encode(test[:, 0])
    traj = latent_rollout(model)(z0, max(CONTROL_HORIZONS))
    flat_true = x_std.reshape(-1, x_std.shape[-1])
    flat_pred = probe(encode(test.reshape(-1, test.shape[-1])))
    state_r2 = float(
        1 - ((flat_pred - flat_true) ** 2).sum() / ((flat_true - flat_true.mean(0)) ** 2).sum()
    )
    skill = {}
    for h in CONTROL_HORIZONS:
        mse = float(((probe(traj[:, h]) - x_std[:, h]) ** 2).mean())
        persist = float(((x_std[:, 0] - x_std[:, h]) ** 2).mean())
        skill[f"h{h}"] = 1.0 - mse / persist
        # ceiling: the true latent at h read through the same probe (probe error only)
        ceiling = float(((probe(encode(test[:, h])) - x_std[:, h]) ** 2).mean())
        skill[f"h{h}_ceiling"] = 1.0 - ceiling / persist
    frames = simulate_lorenz96_batch(128, 1, rng=rng)[:, 0]
    roll = latent_rollout(model)

    def probed_rollout(z: FloatArray, k: int) -> FloatArray:
        return probe(roll(z, k))

    curve = separation_curve(encode, probed_rollout, frames, epsilon=1e-3, k=120, rng=rng)
    sat = saturation_distance(probe(encode(frames)), rng)
    probed = growth_fit(curve, sat, dt=SAMPLE_DT, safe=True)["growth_rate"]
    return {"state_r2": state_r2, "forecast_skill": skill, "probed_growth_rate": probed}


def measure(
    name: str, variant: Variant, profile_name: str, seed: int, reference: float
) -> dict[str, Any]:
    profile = PROFILES[profile_name]
    rng = seed_everything(seed)
    if variant.varied_forcing:
        per = profile.n_trajectories // len(FORCINGS)
        parts = [
            simulate_lorenz96_batch(per, profile.n_steps, forcing=f, rng=rng) for f in FORCINGS
        ]
        train = np.concatenate(parts)
        forcing_of = np.repeat(FORCINGS, per)
    else:
        train = simulate_lorenz96_batch(profile.n_trajectories, profile.n_steps, rng=rng)
    mean, std = float(train.mean()), float(train.std())
    standardised = (train - mean) / std
    t0 = time.perf_counter()
    model, stds = train_variant(
        standardised, variant, n_steps=profile.train_steps * variant.steps_factor, seed=seed
    )
    out: dict[str, Any] = {
        "seed": seed,
        "data_sha256": array_sha256(standardised),
        "train_seconds": time.perf_counter() - t0,
        "final_latent_std": stds[-1],
        "collapsed": stds[-1] < 1e-2,
    }
    frames = simulate_lorenz96_batch(profile.n_test, 1, rng=rng)[:, 0]
    encode = standardised_encoder(model, mean, std)
    z0 = encode(frames)
    saturation = saturation_distance(z0, rng)
    k = profile.rollout_k
    if variant.stochastic:
        generator = torch.Generator().manual_seed(seed)
        shared = torch.randn((frames.shape[0], k, NOISE_DIM), generator=generator)

        def shared_rollout(z: FloatArray, steps: int) -> FloatArray:
            r = model.rollout(torch.as_tensor(z, dtype=torch.float32), steps, noise=shared)
            return np.asarray(r.numpy(), dtype=np.float64)

        def sampled_rollout(z: FloatArray, steps: int) -> FloatArray:
            r = model.rollout(torch.as_tensor(z, dtype=torch.float32), steps, generator=generator)
            return np.asarray(r.numpy(), dtype=np.float64)

        curve = separation_curve(encode, shared_rollout, frames, epsilon=1e-3, k=k, rng=rng)
        spread = ensemble_spread_curve(sampled_rollout, z0, k=k, n_members=ENSEMBLE_MEMBERS)
        out["growth_rate"] = growth_fit(curve, saturation, dt=SAMPLE_DT, safe=True)["growth_rate"]
        out["spread_growth_rate"] = growth_fit(spread, saturation, dt=SAMPLE_DT, safe=True)[
            "growth_rate"
        ]
    else:
        curve = separation_curve(encode, latent_rollout(model), frames, epsilon=1e-3, k=k, rng=rng)
        out["growth_rate"] = growth_fit(curve, saturation, dt=SAMPLE_DT, safe=True)["growth_rate"]
    if variant.varied_forcing:
        test = np.concatenate(
            [simulate_lorenz96_batch(8, 20, forcing=f, rng=rng) for f in FORCINGS]
        )
        y_test = np.repeat(FORCINGS, 8 * 20).astype(np.float64)
        z_train = encode(train[:, ::10].reshape(-1, train.shape[2]))
        y_train = np.repeat(forcing_of, train[:, ::10].shape[1]).astype(np.float64)
        z_test = encode(test.reshape(-1, test.shape[2]))
        out["forcing_readout_r2"] = ridge_r2(z_train, y_train, z_test, y_test)
    if not variant.stochastic:
        out["controls"] = controls(model, encode, train, mean, std, seed)
    out["relative_error"] = (
        None if out["growth_rate"] is None else abs(out["growth_rate"] - reference) / reference
    )
    print(f"{name} seed {seed}: {json.dumps({k: v for k, v in out.items() if k != 'data_sha256'})}",
          flush=True)  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("results/exploratory"))
    parser.add_argument("--profile", choices=("full", "smoke"), default="full")
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS))
    parser.add_argument("--sweep", action="store_true", help="run the SWEEP variants")
    parser.add_argument(
        "--all-deterministic", action="store_true", help="every deterministic variant"
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="amendment 10: the frozen fix on the unused seeds CONFIRM_SEEDS",
    )
    parser.add_argument("--name", default=None, help="file stem of the record (default by mode)")
    args = parser.parse_args(argv)
    prov = provenance()  # read before the run: a commit made while it trains is not its code
    if args.sweep:
        args.variants = list(SWEEP)
    if args.all_deterministic:
        # The STATS variants are left out: they are run by name, into a record of their own.
        args.variants = [n for n, v in {**VARIANTS, **SWEEP}.items() if not v.stochastic]
    profile = PROFILES[args.profile]
    seeds = list(profile.seeds)
    if args.confirm:
        args.variants = [CONFIRM_VARIANT]
        seeds = list(CONFIRM_SEEDS)
    t0 = time.perf_counter()
    references = {}
    for seed in seeds:
        rng = seed_everything(seed)
        references[seed] = leading_lyapunov_lorenz96(
            n_steps=profile.reference_steps, burn_in=5000, rng=rng
        )
    print("reference Lyapunov", references, flush=True)
    runs = {
        name: [measure(name, ALL_VARIANTS[name], args.profile, s, references[s]) for s in seeds]
        for name in args.variants
    }
    summary = {
        name: {
            "growth_rate": [r["growth_rate"] for r in rs],
            "spread_growth_rate": [r.get("spread_growth_rate") for r in rs],
            "collapsed": [r["collapsed"] for r in rs],
            "forcing_readout_r2": [r.get("forcing_readout_r2") for r in rs],
            "controls": [r.get("controls") for r in rs],
        }
        for name, rs in runs.items()
    }
    record = {
        **prov,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "profile": args.profile,
        "seeds": seeds,
        "data_sha256": combined_sha256([r["data_sha256"] for rs in runs.values() for r in rs]),
        "reference_lyapunov": references,
        "variants": {n: ALL_VARIANTS[n].__dict__ for n in args.variants},
        "noise_dim": NOISE_DIM,
        "epsilon": 1e-3,
        "summary": summary,
        "runs": runs,
        "wall_seconds": time.perf_counter() - t0,
    }
    if args.confirm:
        errors = [r["relative_error"] for r in runs[CONFIRM_VARIANT]]
        record["verdict"] = {
            "criterion": f"relative error of the growth rate <= {CONFIRM_TOLERANCE} on every seed",
            "relative_error": errors,
            "supported": all(e is not None and e <= CONFIRM_TOLERANCE for e in errors),
        }
    args.out.mkdir(parents=True, exist_ok=True)
    kind = "-confirm" if args.confirm else "-sweep" if args.sweep else ""
    suffix = (kind or ("-controls" if args.all_deterministic else "")) + (
        "" if args.profile == "full" else f"-{args.profile}"
    )
    path = args.out / f"{args.name or 'contraction-lorenz' + suffix}.json"
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"wrote {path} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
