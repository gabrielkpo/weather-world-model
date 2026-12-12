"""Exploratory: do the learned model's errors grow in the directions of the true Lorenz-96 errors?

A random-weight model passes the growth-rate criterion of amendment 10 (its random residual
predictor separates nearby states at about the right rate), so this measures the direction of
growth instead. From each test state ``x0`` and one perturbation ``d0`` (std ``1e-3`` of the
state RMS), with states standardised by the training mean and std:

- ``true``: the twin separation of the simulator, ``F_t(x0 + d0) - F_t(x0)``;
- ``model``: the twin separation of the latent rollouts read through the ridge state probe of
  :func:`explore_contraction_lorenz.controls`, ``P(R_t(E(x0 + d0))) - P(R_t(E(x0)))``;
- ``blv``: the leading backward Lyapunov vector at the true state, from tangent vectors
  integrated from a spin-up of ``SPIN_UP`` time units with renormalisation.

Reported per horizon ``h`` (frames of 0.05 time units): the median over test states of
``|cos(model, true)|``, ``|cos(model, blv)|`` and, for the simulator itself, ``|cos(true, blv)|``.
Two random directions in 40 dimensions give about 0.13. Each value is measured for the trained
model (the amendment 10 setting) and for the same architecture with untrained weights.

Run: ``uv run python scripts/explore_lorenz_direction.py --seeds 0 1 2``.
"""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from explore_contraction_lorenz import (
    ALL_VARIANTS,
    CONFIRM_VARIANT,
    FloatArray,
    VariantJEPA,
    combined_sha256,
    ridge_fit,
    train_variant,
)

from weather_world_model.calibration.lorenz96 import (
    _rk4_tangent_step,
    integrate_lorenz96,
    simulate_lorenz96_batch,
)
from weather_world_model.calibration.run import PROFILES
from weather_world_model.jepa import latent_rollout, standardised_encoder
from weather_world_model.records import array_sha256, provenance
from weather_world_model.seeding import seed_everything

HORIZONS = (1, 2, 5, 10, 20)
EPSILON = 1e-3
N_TEST = 64
SPIN_UP = 20.0  # time units of tangent spin-up before a test state
CRITERION_HORIZON = 5  # amendment 11
CRITERION_THRESHOLD = 0.5  # normalised score on every seed
DT, SAMPLE_EVERY = 0.01, 5  # integrator step and steps per frame (0.05 time units)


def abs_cos(a: FloatArray, b: FloatArray) -> FloatArray:
    """Row-wise ``|cos|`` between ``(B, n)`` arrays."""
    num = np.abs((a * b).sum(-1))
    return np.asarray(num / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-30))


def states_with_blv(
    rng: np.random.Generator, n_states: int, k: int
) -> tuple[FloatArray, FloatArray]:
    """Test states ``(B, n)`` and the leading backward Lyapunov vector along ``k`` frames."""
    x0 = simulate_lorenz96_batch(n_states, 1, rng=rng)[:, 0]
    states, vectors = [], []
    for x in x0:
        v = rng.standard_normal((x.shape[0], 1))
        for _ in range(int(SPIN_UP / DT)):
            x, v = _rk4_tangent_step(x, v, 8.0, DT)
            v /= np.linalg.norm(v)
        vs = [v[:, 0].copy()]
        start = x.copy()
        for _ in range(k):
            for _ in range(SAMPLE_EVERY):
                x, v = _rk4_tangent_step(x, v, 8.0, DT)
                v /= np.linalg.norm(v)
            vs.append(v[:, 0].copy())
        states.append(start)
        vectors.append(np.stack(vs))
    return np.stack(states), np.stack(vectors)


def direction_scores(
    model: VariantJEPA,
    mean: float,
    std: float,
    probe_w: FloatArray,
    x0: FloatArray,
    blv: FloatArray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    k = max(HORIZONS)
    encode = standardised_encoder(model, mean, std)
    roll = latent_rollout(model)
    rms = np.sqrt((x0**2).mean(-1, keepdims=True))
    d0 = EPSILON * rms * rng.standard_normal(x0.shape)
    true = (integrate_lorenz96(x0 + d0, k) - integrate_lorenz96(x0, k)) / std

    def probe(z: FloatArray) -> FloatArray:
        return np.asarray(z @ probe_w[:-1] + probe_w[-1])

    model_sep = probe(roll(encode(x0 + d0), k)) - probe(roll(encode(x0), k))
    # Ceiling: a perfect predictor, i.e. the true twin states encoded and read through the probe.
    twin, base = integrate_lorenz96(x0 + d0, k), integrate_lorenz96(x0, k)
    flat = (-1, x0.shape[1])
    ceiling_sep = (probe(encode(twin.reshape(flat))) - probe(encode(base.reshape(flat)))).reshape(
        twin.shape
    )
    out: dict[str, Any] = {}
    for h in HORIZONS:
        out[f"h{h}"] = {
            "model_vs_true": float(np.median(abs_cos(model_sep[:, h], true[:, h]))),
            "model_vs_blv": float(np.median(abs_cos(model_sep[:, h], blv[:, h]))),
            "true_vs_blv": float(np.median(abs_cos(true[:, h], blv[:, h]))),
            "ceiling_vs_true": float(np.median(abs_cos(ceiling_sep[:, h], true[:, h]))),
        }
    return out


def measure(seed: int, profile_name: str, variant_name: str = CONFIRM_VARIANT) -> dict[str, Any]:
    profile = PROFILES[profile_name]
    variant = ALL_VARIANTS[variant_name]
    rng = seed_everything(seed)
    train = simulate_lorenz96_batch(profile.n_trajectories, profile.n_steps, rng=rng)
    mean, std = float(train.mean()), float(train.std())
    standardised = (train - mean) / std
    x0, blv = states_with_blv(rng, N_TEST, max(HORIZONS))
    result: dict[str, Any] = {"seed": seed, "data_sha256": array_sha256(standardised)}
    for name, steps in (("trained", profile.train_steps * variant.steps_factor), ("random", 0)):
        model, _ = train_variant(standardised, variant, n_steps=steps, seed=seed)
        encode = standardised_encoder(model, mean, std)
        frames = train[:, ::5].reshape(-1, train.shape[2])
        w = ridge_fit(encode(frames), (frames - mean) / std)
        result[name] = direction_scores(
            model, mean, std, w, x0, blv, np.random.default_rng([seed, 11])
        )
        print(seed, name, json.dumps(result[name]), flush=True)
    h = f"h{CRITERION_HORIZON}"
    trained, rand = result["trained"][h]["model_vs_true"], result["random"][h]["model_vs_true"]
    ceiling = result["trained"][h]["ceiling_vs_true"]
    # Undefined when the ceiling is not above the floor: no score, hence no support.
    result["normalised_score"] = (trained - rand) / (ceiling - rand) if ceiling > rand else None
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("results/exploratory"))
    parser.add_argument("--profile", choices=("full", "smoke"), default="full")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--name", default="direction-lorenz")
    deterministic = sorted(n for n, v in ALL_VARIANTS.items() if not v.stochastic)
    parser.add_argument("--variant", default=CONFIRM_VARIANT, choices=deterministic)
    args = parser.parse_args(argv)
    prov = provenance()  # read before the run: a commit made while it trains is not its code
    t0 = time.perf_counter()
    runs = [measure(s, args.profile, args.variant) for s in args.seeds]
    record = {
        **prov,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "profile": args.profile,
        "variant": args.variant,
        "seeds": args.seeds,
        "data_sha256": combined_sha256([r["data_sha256"] for r in runs]),
        "epsilon": EPSILON,
        "horizons": list(HORIZONS),
        "n_test": N_TEST,
        "spin_up": SPIN_UP,
        "runs": runs,
        "verdict": {
            "criterion": (
                f"(trained - random) / (ceiling - random) of |cos(model, true)| at "
                f"h{CRITERION_HORIZON} >= {CRITERION_THRESHOLD} on every seed"
            ),
            "normalised_score": [r["normalised_score"] for r in runs],
            "supported": all(
                r["normalised_score"] is not None and r["normalised_score"] >= CRITERION_THRESHOLD
                for r in runs
            ),
        },
        "wall_seconds": time.perf_counter() - t0,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.name}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {path} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
