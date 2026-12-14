"""Exploratory analysis: does the Lorenz-96 fix for latent contraction carry over to the QG world?

Not a protocol result. On Lorenz-96 (``scripts/explore_contraction_lorenz.py``), variance and
covariance terms much stronger than the default, on the encoder latents only, brought the
one-step JEPA's growth rate from about 0.1 to 1.4 to 1.65 against 1.69. This script trains the
one-step model on the QG world of the step-2 rerun (profile ``full``, encoder without
normalisation, amendment 6) with those settings and measures W-A, W-P and W-C exactly as the
runner does. The reference is the one-step model of ``results/qg/qg-stationary-nonorm.json``
(same data seed and profile; default weights 1 and 0.04, latent 32).

Run: ``uv run python scripts/explore_contraction_qg.py --out results/exploratory`` (the three
variants of ``BASE``; other variants by name with ``--variants``, and ``--name`` for the file stem).
``--predictor-sweep`` instead trains the reference model longer (10 000 steps) or with a wider
predictor (hidden width 512), one change at a time.

``--controls`` adds, for each variant and seed, what tells a learned growth rate from an
accidental one (on Lorenz-96 untrained weights reach the true rate too):

- ``untrained``: the same architecture at its initial weights (the trained model's own
  initialisation), through every measure;
- ``rollout_readouts``: probes on rolled-out latents against persistence (as W-R);
- ``direction``: simulator twins (a start state and a copy perturbed by 1e-3) are encoded at
  several horizons. The model's twin separation, rolled out from the two encoded starts, is
  compared with the separation of the encoded true twins in the same latent: cosine (a
  perfect predictor gives 1; ``identity`` is a predictor that changes nothing) and ratio of
  the separation norms to the initial one (latent growth of the truth and of the model).
"""

import argparse
import json
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from weather_world_model.jepa import JEPAConfig, SequenceJEPA, encode_numpy
from weather_world_model.records import array_sha256, provenance
from weather_world_model.seeding import seed_everything
from weather_world_model.worlds.qg import DIAGNOSTIC_NAMES, twin_runs
from weather_world_model.worlds.qg_data import (
    PROFILES,
    Profile,
    QGData,
    simulate,
    stationarity_check,
)
from weather_world_model.worlds.qg_eval import evaluate_model, train_or_load, true_predictability

VARIANTS: dict[str, dict[str, float | int]] = {
    "k1_reg10": {"var_weight": 10.0, "cov_weight": 0.4, "latent_dim": 32},
    "k1_reg100": {"var_weight": 100.0, "cov_weight": 4.0, "latent_dim": 32},
    "k1_reg100_dim64": {"var_weight": 100.0, "cov_weight": 4.0, "latent_dim": 64},
    "k1_reg10_dim128": {"var_weight": 10.0, "cov_weight": 0.4, "latent_dim": 128},
    "k1_reg10_dim256": {"var_weight": 10.0, "cov_weight": 0.4, "latent_dim": 256},
}
VARIANTS.update(
    {
        # Default weights and latent 32 (the reference model), one change each.
        "k1_steps10k": {"train_steps": 10_000},
        "k1_hidden512": {"hidden_dim": 512},
    }
)
# One-at-a-time grid around the reference (width 128, weights x1, 3 000 steps), exploratory.
VARIANTS.update({f"k1_hidden{w}": {"hidden_dim": w} for w in (64, 256, 1024)})
VARIANTS.update(
    {f"k1_reg{m}": {"var_weight": float(m), "cov_weight": 0.04 * m} for m in (3, 30, 300)}
)
VARIANTS.update({f"k1_steps{n // 1000}k": {"train_steps": n} for n in (1_000, 6_000)})
# Controls of the x300 value: the reference and stronger weights, all with --controls.
VARIANTS["k1_ref"] = {}
VARIANTS.update(
    {f"k1_reg{m}": {"var_weight": float(m), "cov_weight": 0.04 * m} for m in (1000, 3000)}
)
BASE = ("k1_reg10", "k1_reg100", "k1_reg100_dim64")  # the default run, contraction-qg.json
LATENT_SWEEP = ("k1_reg10_dim128", "k1_reg10_dim256")
PREDICTOR_SWEEP = ("k1_steps10k", "k1_hidden512")
DIRECTION_HORIZONS = (1, 2, 5, 10, 20, 40)  # snapshots
DIRECTION_DRAWS = 4  # perturbations per start state
DIRECTION_EPSILON = 1e-3


def twin_frames(data: QGData, profile: Profile, seed: int) -> NDArray[np.float32]:
    """Standardised winds of simulator twins, ``(n, 1 + len(H), 2, 2, H, W)``.

    Axis 1 is the start then each horizon of ``DIRECTION_HORIZONS``; axis 2 the twin (clean,
    perturbed). ``DIRECTION_DRAWS`` perturbations per W-A start state.
    """
    rng = np.random.default_rng([seed, 23])
    keep = {0, *DIRECTION_HORIZONS}
    out = []
    for start in data.starts:
        for _ in range(DIRECTION_DRAWS):
            twins = twin_runs(
                start,
                epsilon=DIRECTION_EPSILON,
                n_samples=max(DIRECTION_HORIZONS),
                sample_every=profile.sample_every,
                rng=rng,
            )
            frames = []
            for s, pair in enumerate(twins):
                if s in keep:
                    winds = [np.stack([m.velocity()[0][0], m.velocity()[1][0]]) for m in pair]
                    frames.append(np.stack(winds))
            out.append(np.stack(frames))
    return ((np.stack(out) - data.mean) / data.std).astype(np.float32)


def _cos(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    num = (a * b).sum(-1)
    return np.asarray(num / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-30))


def direction_scores(model: SequenceJEPA, twins: NDArray[np.float32]) -> dict[str, Any]:
    """Median over twins, per horizon, of the cosines and norm ratios described in the module
    docstring."""
    n, t = twins.shape[:2]
    z = encode_numpy(model, twins.reshape(-1, *twins.shape[3:])).reshape(n, t, 2, -1)
    true_sep = z[:, :, 1] - z[:, :, 0]
    k = max(DIRECTION_HORIZONS)
    with torch.no_grad():
        rolled = [
            np.asarray(
                model.rollout(torch.as_tensor(z[:, 0, j], dtype=torch.float32), k).numpy(),
                dtype=np.float64,
            )
            for j in (0, 1)
        ]
    norm0 = np.linalg.norm(true_sep[:, 0], axis=-1) + 1e-30
    out: dict[str, Any] = {"n_twins": n}
    for i, h in enumerate(DIRECTION_HORIZONS, start=1):
        model_sep = rolled[1][:, h] - rolled[0][:, h]
        out[f"h{h}"] = {
            "model_vs_true": float(np.median(_cos(model_sep, true_sep[:, i]))),
            "identity_vs_true": float(np.median(_cos(true_sep[:, 0], true_sep[:, i]))),
            "true_growth": float(np.median(np.linalg.norm(true_sep[:, i], axis=-1) / norm0)),
            "model_growth": float(np.median(np.linalg.norm(model_sep, axis=-1) / norm0)),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("results/exploratory"))
    parser.add_argument("--profile", choices=sorted(PROFILES), default="full")
    parser.add_argument("--variants", nargs="*", default=list(BASE), choices=sorted(VARIANTS))
    parser.add_argument("--name", default=None, help="file stem of the record (default by mode)")
    sweep = parser.add_mutually_exclusive_group()
    sweep.add_argument("--latent-sweep", action="store_true", help="run LATENT_SWEEP only")
    sweep.add_argument("--predictor-sweep", action="store_true", help="run PREDICTOR_SWEEP only")
    parser.add_argument("--controls", action="store_true", help="untrained, rollout, direction")
    parser.add_argument(
        "--pinned-commit",
        default=None,
        help="commit the package was installed from, recorded when the run has no Git metadata",
    )
    args = parser.parse_args(argv)
    if args.latent_sweep:
        args.variants = list(LATENT_SWEEP)
    if args.predictor_sweep:
        args.variants = list(PREDICTOR_SWEEP)
    t0 = time.perf_counter()
    prov = provenance()  # read before the run: a commit made while it trains is not its code
    profile = PROFILES[args.profile]
    data = simulate(profile)
    ke = DIAGNOSTIC_NAMES.index("kinetic_energy")
    stationarity = stationarity_check(data.diags["train"][..., ke], profile.stationarity_tolerance)
    truth = true_predictability(data, profile, profile.seeds[0])
    print("truth", json.dumps(truth), flush=True)
    twins = twin_frames(data, profile, profile.seeds[0]) if args.controls else None
    runs: dict[str, list[dict[str, Any]]] = {}
    for name in args.variants:
        runs[name] = []
        overrides = dict(VARIANTS[name])
        run_profile = replace(
            profile, train_steps=int(overrides.pop("train_steps", profile.train_steps))
        )
        for seed in profile.seeds:
            cfg = JEPAConfig(
                encoder="conv",
                input_shape=(2, *data.frames["train"].shape[-2:]),
                batch_size=profile.batch_size,
                conv_channels=profile.conv_channels,
                log_every=max(1, run_profile.train_steps // 50),
                conv_norm="none",
                **overrides,  # type: ignore[arg-type]
            )
            model, info = train_or_load(cfg, data, run_profile, seed, name, None)
            res = evaluate_model(model, data, profile, seed, dynamics=True, rollouts=args.controls)
            if twins is not None:
                res["direction"] = direction_scores(model, twins)
                seed_everything(seed)  # as train_jepa: the trained model's own initial weights
                blank = SequenceJEPA(cfg).eval()
                res["untrained"] = {
                    **evaluate_model(blank, data, profile, seed, dynamics=True, rollouts=True),
                    "direction": direction_scores(blank, twins),
                }
                print(name, seed, "direction", json.dumps(res["direction"]), flush=True)
                print(name, seed, "untrained", json.dumps(
                    {"growth": res["untrained"]["predictability"]["eps0.001"].get("growth_rate"),
                     "direction": res["untrained"]["direction"]}), flush=True)  # fmt: skip
            runs[name].append({"seed": seed, **info, **res})
            pred = res["predictability"]
            print(name, seed, json.dumps({k: v.get("growth_rate") for k, v in pred.items()
                                          if isinstance(v, dict)}), flush=True)  # fmt: skip
    if args.pinned_commit and prov.get("code_commit") == "unknown":
        prov = {
            "code_commit": args.pinned_commit,
            "code_dirty": False,
            "code_commit_source": "pinned install, no Git metadata at run time",
        }
    record = {
        **prov,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "profile": args.profile,
        "config": asdict(profile),
        "conv_norm": "none",
        "data_sha256": array_sha256(data.frames["train"]),
        "variants": {n: VARIANTS[n] for n in args.variants},
        "stationarity": stationarity,
        "truth": truth,
        "controls": (
            {
                "horizons": list(DIRECTION_HORIZONS),
                "draws_per_start": DIRECTION_DRAWS,
                "epsilon": DIRECTION_EPSILON,
            }
            if args.controls
            else None
        ),
        "runs": runs,
        "wall_seconds": time.perf_counter() - t0,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    sweep_name = "-latent" if args.latent_sweep else "-predictor" if args.predictor_sweep else ""
    sweep_name += "-controls" if args.controls else ""
    suffix = sweep_name + ("" if args.profile == "full" else f"-{args.profile}")
    path = args.out / f"{args.name or 'contraction-qg' + suffix}.json"
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(f"wrote {path} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
