import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from state_model.filtering.numerics import gaussian_logpdf, logsumexp
from state_model.filtering.fsm import GUARDS, MIN_DWELL, GuardedFSM, guard_features
from state_model.filtering import MEASUREMENTS, SLOPES
from state_model.training.baum_welch import fit
from state_model.training.data import load_omen_csv
from state_model.training.initialization import initialize_model
from .cli import filtered_posteriors
from .plots import plt, theme, save, COLORS, PALETTE

WINDOWS = (30, 45, 60, 75, 90, 105, 120)
SHRINKAGES = (1.0, 0.75, 0.5, 0.25, 0.1, 0.0)
COMMON_WARMUP = 119
BOOTSTRAP = 2000
HORIZONS = (30, 60, 120)
TARGETS = ("cpu_temp", "gpu_temp")
IDLE = "Idle"


def runs(values):
    values = np.asarray(values)
    if not len(values):
        return iter(())
    cuts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    return zip(cuts[:-1], cuts[1:])


def split_synthetic(path, out, fraction, seed, warmup):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    if not rows or "stress_type" not in (fields or []):
        raise ValueError("Synthetic split requires stress_type labels")
    if not all(
        rows[i]["timestamp"] < rows[i + 1]["timestamp"] for i in range(len(rows) - 1)
    ):
        raise ValueError("Synthetic split requires sorted, unique timestamps")
    from datetime import datetime

    timestamps = [datetime.fromisoformat(r["timestamp"].strip()) for r in rows]
    if any(
        (b - a).total_seconds() != 1 for a, b in zip(timestamps[:-1], timestamps[1:])
    ):
        raise ValueError(
            "Synthetic block splitting requires a gap-free 1 Hz CSV; use --train and --eval for real recordings"
        )
    labels = np.array([r["stress_type"].strip() for r in rows])
    if np.isin(labels, ["", "UNKNOWN"]).any():
        raise ValueError("Synthetic split requires known workload labels")
    # The simulated short bursts have idle gaps below this threshold.
    # Midpoints retain idle context on each side of the split.
    min_idle = max(300, 2 * (warmup + 1) + 60)
    cuts = (
        [0]
        + [
            (a + b) // 2
            for a, b in runs(labels == IDLE)
            if labels[a] == IDLE and b - a >= min_idle and a > 0 and b < len(rows)
        ]
        + [len(rows)]
    )
    groups = defaultdict(list)
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        active = Counter(s for s in labels[a:b] if s != IDLE)
        if not active:
            raise ValueError(
                "Idle-only block; use explicit --train and --eval recordings"
            )
        groups[active.most_common(1)[0][0]].append((i, a, b))
    if any(len(g) < 2 for g in groups.values()):
        raise ValueError(
            "Need at least two blocks per workload; use explicit recordings"
        )

    rng = np.random.default_rng(seed)
    train, test, manifest = [], [], []
    folder = out / "splits"
    folder.mkdir(parents=True, exist_ok=True)
    for workload, blocks in sorted(groups.items()):
        count = max(1, min(len(blocks) - 1, round(fraction * len(blocks))))
        held = set(rng.choice(len(blocks), count, replace=False).tolist())
        for j, (i, a, b) in enumerate(blocks):
            split = "eval" if j in held else "train"
            dest = folder / f"{split}_{i:02d}.csv"
            with dest.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows[a:b])
            (test if j in held else train).append(dest)
            manifest.append(
                dict(
                    path=str(dest),
                    workload=workload,
                    split=split,
                    start=rows[a]["timestamp"],
                    end=rows[b - 1]["timestamp"],
                    rows=int(b - a),
                )
            )
    (out / "split.json").write_text(
        json.dumps(
            {
                "source": str(path),
                "seed": seed,
                "idle_gap_rows": min_idle,
                "blocks": sorted(manifest, key=lambda x: x["start"]),
            },
            indent=2,
        )
    )
    return sorted(train), sorted(test)


def persistence_scale(train, index, horizon, start):
    errors = []
    for data in train:
        y = data.features[:, index]
        if len(y) <= start + horizon:
            continue
        delta = y[start + horizon :] - y[start:-horizon]
        errors.append(delta[np.isfinite(delta)])
    error = np.concatenate(errors) if errors else np.array([])
    if not len(error):
        raise ValueError("No valid training pairs for the persistence baseline")
    return max(0.1, float(np.sqrt(np.mean(error**2))))


def forecast_scores(data, model, posterior, start, baselines, horizons):
    scores = []
    for h in horizons:
        origins = np.arange(start, len(data.features) - h)
        weights = posterior[origins - 29] @ np.linalg.matrix_power(model.transitions, h)
        with np.errstate(divide="ignore"):
            log_weights = np.log(weights)
        for name in TARGETS:
            j = model.feature_names.index(name)
            now, truth = data.features[origins, j], data.features[origins + h, j]
            valid = np.isfinite(now) & np.isfinite(truth)
            if not valid.any():
                continue
            y, current = truth[valid], now[valid]
            mu = model.means[:, j] * model.scaler_std[j] + model.scaler_mean[j]
            var = model.covariances[:, j, j] * model.scaler_std[j] ** 2
            terms = -0.5 * (np.log(2 * np.pi * var) + (y[:, None] - mu) ** 2 / var)
            logp = logsumexp(log_weights[valid] + terms, axis=1)
            prediction = weights[valid] @ mu
            sd = baselines[name, h]
            persistence_logp = -0.5 * (
                np.log(2 * np.pi * sd**2) + ((y - current) / sd) ** 2
            )
            scores.append(
                dict(
                    target=name,
                    horizon=h,
                    n=len(y),
                    log_score=float(logp.mean()),
                    persistence_log_score=float(persistence_logp.mean()),
                    log_skill=float((logp - persistence_logp).mean()),
                    mae=float(np.abs(y - prediction).mean()),
                    persistence_mae=float(np.abs(y - current).mean()),
                )
            )
    return scores


def event_delays(data, path, states, start, limit):
    labels = np.asarray(data.workload)
    known = ~np.isin(labels, ["UNKNOWN", ""])
    active = labels != IDLE
    events = []
    for a, b in runs(active):
        if a < max(start, 30) or not known[a - 1 : a + 1].all():
            continue
        if not known[a : min(b, a + limit + 1)].all():
            continue
        if not data.present[a - 1 : a + 1].all():
            continue
        # Do not score a right-censored final interval with incomplete follow-up.
        if b == len(labels) and b - a <= limit:
            continue
        target = "LOAD_RISING" if active[a] else "COOLING"
        state = states.index(target)
        event = dict(timestamp=data.timestamps[a].isoformat(), target=target)
        if path[a - 1] == state:
            events.append(dict(event, status="already_reported", delay=None))
            continue
        hits = np.flatnonzero(path[a : min(b, a + limit + 1)] == state)
        events.append(
            dict(
                event,
                status="detected" if len(hits) else "missed",
                delay=int(hits[0]) if len(hits) else None,
            )
        )
    return events


def replay_guards(data, model, raw_map):
    fsm = GuardedFSM(model.states, model.mask)
    raw = data.features[:, : len(MEASUREMENTS)]
    path = []
    for t, candidate in enumerate(raw_map, start=29):
        derived = dict(zip(SLOPES, data.features[t, len(MEASUREMENTS) :]))
        flags = guard_features(list(MEASUREMENTS), raw[t - 29 : t + 1], derived)
        state = fsm.update(
            model.states[int(candidate)], flags, data.timestamps[t].timestamp()
        )
        path.append(model.states.index(state))
    return np.asarray(path, dtype=int)


def evaluate(data, model, start, baselines, horizons, event_limit, fixed_guard_data):
    posterior, guarded = filtered_posteriors(data, model)
    if posterior.shape != (len(data.features) - 29, len(model.states)):
        raise ValueError("Expected the existing 30-row packet / 29-row offset")
    raw_map = posterior.argmax(axis=1)
    offset = start - 29
    full_map, full_guarded = [np.r_[np.full(29, -1), p] for p in (raw_map, guarded)]
    m, g = raw_map[offset:], guarded[offset:]
    if data.timestamps != fixed_guard_data.timestamps:
        raise ValueError("Fixed guard data must align with the HMM recording")
    fixed_guarded = replay_guards(fixed_guard_data, model, raw_map)
    full_fixed = np.r_[np.full(29, -1), fixed_guarded]
    fixed = fixed_guarded[offset:]
    fixed_disagreement = fixed != m
    disagreement = m != g
    longest = max((b - a for a, b in runs(disagreement) if disagreement[a]), default=0)

    # Replay rejection reasons using the very same predicates and packet history.
    reasons = Counter()
    entered = 29
    raw = data.features[:, : len(MEASUREMENTS)]
    for t in range(30, len(data.features)):
        old, candidate, actual = full_guarded[t - 1], full_map[t], full_guarded[t]
        if actual != old:
            entered = t
        if t < start or actual == candidate:
            continue
        source, target = model.states[old], model.states[candidate]
        if not model.mask[old, candidate]:
            reasons["topology"] += 1
        elif t - entered < MIN_DWELL[source]:
            reasons["dwell"] += 1
        else:
            derived = dict(zip(SLOPES, data.features[t, len(MEASUREMENTS) :]))
            flags = guard_features(list(MEASUREMENTS), raw[t - 29 : t + 1], derived)
            allowed = GUARDS.get((source, target), lambda f: False)(flags)
            reasons["unexplained" if allowed else "predicate"] += 1

    def path_metrics(path):
        change = path[1:] != path[:-1]
        return dict(
            switches=int(change.sum()),
            switches_per_hour=float(change.sum() * 3600 / max(1, len(path) - 1)),
            forbidden=int((change & ~model.mask[path[:-1], path[1:]]).sum()),
            occupancy=dict(
                zip(
                    model.states,
                    (
                        np.bincount(path, minlength=len(model.states)) / len(path)
                    ).tolist(),
                )
            ),
        )

    return (
        dict(
            n=len(m),
            forecast=forecast_scores(
                data, model, posterior, start, baselines, horizons
            ),
            observation_likelihood=observation_score(data.features[start:], model),
            fixed_guarded_events=event_delays(
                data, full_fixed, model.states, start, event_limit
            ),
            fixed_guarded=path_metrics(fixed),
            fixed_guard_disagreement=float(fixed_disagreement.mean()),
            fixed_guard_longest_disagreement_seconds=int(
                max(
                    (
                        b - a
                        for a, b in runs(fixed_disagreement)
                        if fixed_disagreement[a]
                    ),
                    default=0,
                )
            ),
            map_events=event_delays(data, full_map, model.states, start, event_limit),
            guarded_events=event_delays(
                data, full_guarded, model.states, start, event_limit
            ),
            map=path_metrics(m),
            guarded=path_metrics(g),
            disagreement=float(disagreement.mean()),
            longest_disagreement_seconds=int(longest),
            rejection_reasons=dict(reasons),
        ),
        m,
        g,
        fixed,
    )


def dynamics(model):
    a = model.transitions
    eigenvalues = np.linalg.eigvals(a)
    rest = np.delete(eigenvalues, np.argmin(np.abs(eigenvalues - 1)))
    pi = np.linalg.lstsq(
        np.vstack((a.T - np.eye(len(a)), np.ones(len(a)))),
        np.r_[np.zeros(len(a)), 1.0],
        rcond=None,
    )[0]
    return dict(
        spectral_gap=float(1 - np.max(np.abs(rest))),
        stationary=dict(zip(model.states, pi.tolist())),
        mean_dwell_seconds=dict(
            zip(
                model.states,
                [float(1 / (1 - p)) if p < 1 else None for p in np.diag(a)],
            )
        ),
    )


def summarize(recordings):
    groups = defaultdict(list)
    for r in recordings:
        for score in r["forecast"]:
            groups[score["target"], score["horizon"]].append(score)
    scores = [
        dict(
            target=name,
            horizon=h,
            recordings=len(rows),
            n=sum(r["n"] for r in rows),
            **{
                key: float(np.mean([r[key] for r in rows]))
                for key in (
                    "log_score",
                    "persistence_log_score",
                    "log_skill",
                    "mae",
                    "persistence_mae",
                )
            },
        )
        for (name, h), rows in sorted(groups.items())
    ]
    events = {}
    for decoder in ("map", "guarded", "fixed_guarded"):
        events[decoder] = {}
        for target in ("LOAD_RISING", "COOLING"):
            selected = [
                e
                for r in recordings
                for e in r[f"{decoder}_events"]
                if e["target"] == target
            ]
            delays = [e["delay"] for e in selected if e["status"] == "detected"]
            events[decoder][target] = dict(
                n=len(selected),
                detected=len(delays),
                already_reported=sum(
                    e["status"] == "already_reported" for e in selected
                ),
                missed=sum(e["status"] == "missed" for e in selected),
                detection_rate=len(delays) / len(selected) if selected else None,
                median_delay=float(np.median(delays)) if delays else None,
                p90_delay=float(np.percentile(delays, 90)) if delays else None,
            )
    total = sum(r["n"] for r in recordings)
    return dict(
        forecast=scores,
        events=events,
        disagreement=sum(r["n"] * r["disagreement"] for r in recordings) / total,
        longest_disagreement_seconds=max(
            r["longest_disagreement_seconds"] for r in recordings
        ),
        guarded_switches=sum(r["guarded"]["switches"] for r in recordings),
        guarded_forbidden=sum(r["guarded"]["forbidden"] for r in recordings),
        fixed_guard_disagreement=sum(
            r["n"] * r["fixed_guard_disagreement"] for r in recordings
        )
        / total,
        fixed_guard_longest_disagreement_seconds=max(
            r["fixed_guard_longest_disagreement_seconds"] for r in recordings
        ),
    )


def study_plots(results, paths, states, out, horizons, example, start):
    theme()
    shrinkages = sorted({r["shrinkage"] for r in results}, reverse=True)
    for target in TARGETS:
        fig, axes = plt.subplots(
            1,
            len(horizons),
            figsize=(5 * len(horizons), 4.5),
            squeeze=False,
            layout="constrained",
        )
        for ax, h in zip(axes.flat, horizons):
            for i, s in enumerate(shrinkages):
                rows = [r for r in results if r["shrinkage"] == s]
                vals = [
                    next(
                        (
                            f["log_skill"]
                            for f in r["summary"]["forecast"]
                            if f["target"] == target and f["horizon"] == h
                        ),
                        np.nan,
                    )
                    for r in rows
                ]
                ax.plot(
                    [r["window"] for r in rows],
                    vals,
                    "o-",
                    color=COLORS[i % len(COLORS)],
                    label=f"shrinkage {s:g}",
                )
            ax.axhline(0, color=PALETTE["muted"], ls="--", lw=1)
            ax.set(
                title=f"{h} s forecast",
                xlabel="Feature window (s)",
                ylabel="Log skill (nats / prediction)",
            )
            ax.grid(True)
        axes.flat[0].legend()
        fig.suptitle(f"Held-out {target.replace('_', ' ')} | gain over persistence")
        save(fig, out, f"forecast_{target}.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for col, target in enumerate(("LOAD_RISING", "COOLING")):
        for i, s in enumerate(shrinkages):
            rows = [r for r in results if r["shrinkage"] == s]
            for ax, key in zip(axes[:, col], ("median_delay", "detection_rate")):
                vals = [r["summary"]["events"]["guarded"][target][key] for r in rows]
                ax.plot(
                    [r["window"] for r in rows],
                    vals,
                    "o-",
                    color=COLORS[i % len(COLORS)],
                    label=f"shrinkage {s:g}",
                )
                ax.grid(True)
                ax.set_xlabel("Feature window (s)")
        axes[0, col].set(
            title=target.replace("_", " "), ylabel="Median detected delay (s)"
        )
        axes[1, col].set(ylabel="Fresh detection fraction", ylim=(-0.03, 1.03))
    axes[0, 0].legend()
    save(fig, out, "event_detection.png")

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for i, s in enumerate(shrinkages):
        rows = [r for r in results if r["shrinkage"] == s]
        ax.plot(
            [r["window"] for r in rows],
            [100 * r["summary"]["disagreement"] for r in rows],
            "o-",
            color=COLORS[i % len(COLORS)],
            label=f"shrinkage {s:g}",
        )
    ax.set(
        title="Guarded / MAP disagreement",
        xlabel="Feature window (s)",
        ylabel="Disagreement (%)",
    )
    ax.legend()
    ax.grid(True)
    save(fig, out, "guard_disagreement.png")

    from matplotlib.colors import ListedColormap, BoundaryNorm

    cmap = ListedColormap(COLORS[: len(states)])
    labels = [r["id"] for r in results]
    fig, axes = plt.subplots(
        3, 1, figsize=(15, max(8, len(labels) * 0.55)), layout="constrained"
    )
    for j, ax in enumerate(axes):
        values = np.stack([paths[key][0][j] for key in labels])
        image = ax.imshow(
            values,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            norm=BoundaryNorm(np.arange(len(states) + 1) - 0.5, len(states)),
            extent=[start, start + values.shape[1], len(labels) - 0.5, -0.5],
        )
        ax.set(
            title=("MAP", "Guarded (matched window)", "Guarded (fixed 30 s)")[j],
            xlabel="Seconds from recording start",
            yticks=range(len(labels)),
            yticklabels=labels,
        )
        ax.grid(False)
    bar = fig.colorbar(image, ax=axes, ticks=range(len(states)))
    bar.ax.set_yticklabels([s.replace("_", " ") for s in states])
    fig.suptitle(f"Aligned held-out timelines | {example}")
    save(fig, out, "timelines.png")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(max(16, len(labels) * 0.63), max(7, len(labels) * 0.23)),
        layout="constrained",
    )
    for j, ax in enumerate(axes):
        flat = [np.concatenate([pair[j] for pair in paths[key]]) for key in labels]
        agreement = np.array([[np.mean(a == b) for b in flat] for a in flat])
        image = ax.imshow(agreement, vmin=0, vmax=1, cmap="Purples")
        ax.set(
            title=("MAP", "Guarded (matched window)", "Guarded (fixed 30 s)")[j]
            + " label agreement",
            xticks=range(len(labels)),
            yticks=range(len(labels)),
            xticklabels=labels,
            yticklabels=labels,
        )
        ax.tick_params(axis="x", labelrotation=90, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(False)
    fig.colorbar(image, ax=axes, label="Fraction equal")
    save(fig, out, "state_agreement.png")


def observation_score(raw, model):
    raw = np.asarray(raw, dtype=float)
    observed = np.isfinite(raw)
    n = int(observed.any(axis=1).sum())
    if not len(raw) or not n:
        raise ValueError("Likelihood scoring requires observed feature rows")
    x = (raw - model.scaler_mean) / model.scaler_std
    emission = gaussian_logpdf(x, model.means, model.covariances)
    with np.errstate(divide="ignore"):
        log_a, log_pi = np.log(model.transitions), np.log(model.pi)
    alpha = log_pi + emission[0]
    for row in emission[1:]:
        alpha = row + logsumexp(alpha[:, None] + log_a, axis=0)
    ll = float(logsumexp(alpha))
    # Jacobian for the observed coordinates, useful for auditing the scaler.
    raw_ll = ll - float(observed.sum(axis=0) @ np.log(model.scaler_std))
    return dict(
        rows=len(raw),
        observed_rows=n,
        observed_coordinates=int(observed.sum()),
        total_log_likelihood=ll,
        per_observed_row=ll / n,
        raw_units_per_observed_row=raw_ll / n,
    )


def covariance_diagnostics(model):
    states = {}
    for state, cov in zip(model.states, model.covariances):
        eig = np.linalg.eigvalsh(cov)
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        off = corr[np.triu_indices(len(sd), k=1)]
        states[state] = dict(
            eigenvalues=eig.tolist(),
            min_eigenvalue=float(eig[0]),
            max_eigenvalue=float(eig[-1]),
            condition_number=float(eig[-1] / eig[0]),
            log_determinant=float(np.log(eig).sum()),
            mean_abs_correlation=float(np.mean(np.abs(off))),
            max_abs_correlation=float(np.max(np.abs(off))),
            correlation_matrix=corr.tolist(),
        )
    return dict(
        states=states,
        max_condition_number=max(s["condition_number"] for s in states.values()),
        min_eigenvalue=min(s["min_eigenvalue"] for s in states.values()),
        mean_abs_correlation=float(
            np.mean([s["mean_abs_correlation"] for s in states.values()])
        ),
    )


def bhattacharyya(delta, a, b):
    avg = (a + b) / 2
    location = delta @ np.linalg.solve(avg, delta) / 8
    shape = 0.5 * (
        np.linalg.slogdet(avg)[1]
        - 0.5 * (np.linalg.slogdet(a)[1] + np.linalg.slogdet(b)[1])
    )
    return max(0.0, float(location + shape))


def grouped_ablation(model):
    groups = {
        "cpu_load": ("cpu_usage", "cpu_load_slope"),
        "gpu_load": ("gpu_usage",),
        "cpu_temperature": ("cpu_temp", "cpu_temp_slope"),
        "gpu_temperature": ("gpu_temp", "gpu_temp_slope"),
        "fan": ("fan_rpm", "fan_rpm_slope"),
        "all_thermal": ("cpu_temp", "gpu_temp", "cpu_temp_slope", "gpu_temp_slope"),
        "all_slopes": tuple(SLOPES),
    }
    pairs = []
    for i, first in enumerate(model.states):
        for j in range(i + 1, len(model.states)):
            if not (model.mask[i, j] or model.mask[j, i]):
                continue
            delta = model.means[i] - model.means[j]
            a, b = model.covariances[i], model.covariances[j]
            full = bhattacharyya(delta, a, b)
            losses = {}
            for name, removed in groups.items():
                keep = [
                    k for k, f in enumerate(model.feature_names) if f not in removed
                ]
                reduced = bhattacharyya(
                    delta[keep], a[np.ix_(keep, keep)], b[np.ix_(keep, keep)]
                )
                loss = max(0.0, full - reduced)
                losses[name] = dict(
                    distance_loss=loss,
                    fraction_lost=loss / full if full > 1e-12 else None,
                )
            pairs.append(
                dict(states=[first, model.states[j]], distance=full, groups=losses)
            )
    return dict(groups={k: list(v) for k, v in groups.items()}, pairs=pairs)


def record_metrics(record):
    metrics = dict(
        observation_ll=record["observation_likelihood"]["per_observed_row"],
        guard_disagreement=record["disagreement"],
        fixed_guard_disagreement=record["fixed_guard_disagreement"],
        longest_disagreement=record["longest_disagreement_seconds"],
        fixed_guard_longest_disagreement=record[
            "fixed_guard_longest_disagreement_seconds"
        ],
    )
    scores = record["forecast"]
    if scores:
        metrics["forecast_log_skill"] = float(np.mean([f["log_skill"] for f in scores]))
        # Positive MAE improvement means lower error than persistence.
        metrics["forecast_mae_gain"] = float(
            np.mean([f["persistence_mae"] - f["mae"] for f in scores])
        )
    for f in scores:
        key = f"{f['target']}_{f['horizon']}s"
        metrics[f"log_skill_{key}"] = f["log_skill"]
        metrics[f"mae_gain_{key}"] = f["persistence_mae"] - f["mae"]
    for decoder in ("map", "guarded", "fixed_guarded"):
        for target in ("LOAD_RISING", "COOLING"):
            events = [e for e in record[f"{decoder}_events"] if e["target"] == target]
            if events:
                metrics[f"{decoder}_{target.lower()}_rate"] = sum(
                    e["status"] == "detected" for e in events
                ) / len(events)
    return metrics


def describe(values, draws, seed):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return None
    mean = float(x.mean())
    interval = None
    if len(x) >= 2:
        rng = np.random.default_rng(seed)
        indices = rng.integers(len(x), size=(draws, len(x)))
        interval = np.percentile(x[indices].mean(axis=1), [2.5, 97.5]).tolist()
    return dict(
        n_recordings=len(x),
        mean=mean,
        median=float(np.median(x)),
        sd=float(x.std(ddof=1)) if len(x) > 1 else None,
        ci95=interval,
    )


def metric_statistics(recordings, draws, seed):
    values = defaultdict(list)
    for record in recordings:
        for metric, value in record_metrics(record).items():
            values[metric].append(value)
    return {k: describe(v, draws, seed) for k, v in sorted(values.items())}


def paired_comparisons(results, draws, seed):
    indexed = {(r["window"], r["shrinkage"]): r for r in results}
    windows = sorted({w for w, s in indexed})
    shrinkages = sorted({s for w, s in indexed})
    pairs = []
    for w in windows:
        available = [s for s in shrinkages if (w, s) in indexed]
        ref = max(available)
        pairs += [
            ("shrinkage", indexed[w, ref], indexed[w, s]) for s in available if s != ref
        ]
    for s in shrinkages:
        available = [w for w in windows if (w, s) in indexed]
        ref = 30 if 30 in available else min(available)
        pairs += [
            ("window", indexed[ref, s], indexed[w, s]) for w in available if w != ref
        ]
    comparisons = []
    for kind, ref, candidate in pairs:
        a = {r["csv"]: record_metrics(r) for r in ref["recordings"]}
        b = {r["csv"]: record_metrics(r) for r in candidate["recordings"]}
        if set(a) != set(b):
            raise ValueError(
                "Paired configurations must use the same evaluation recordings"
            )
        # Fixed targets / horizons; fail if the counts differ instead of comparing different data.
        for left, right in zip(ref["recordings"], candidate["recordings"]):
            counts = lambda r: {
                (f["target"], f["horizon"]): f["n"] for f in r["forecast"]
            }
            if left["csv"] != right["csv"] or counts(left) != counts(right):
                raise ValueError(
                    "Forecast evaluation targets do not match across configurations"
                )
        differences = defaultdict(dict)
        for source in sorted(a):
            for key in sorted(a[source].keys() & b[source].keys()):
                if kind == "window" and key == "observation_ll":
                    continue
                differences[key][source] = b[source][key] - a[source][key]
        for metric, by_record in sorted(differences.items()):
            vals = np.array(list(by_record.values()))
            smaller = "disagreement" in metric
            direction = -1 if smaller else 1
            benefit = direction * vals
            comparisons.append(
                dict(
                    kind=kind,
                    reference=ref["id"],
                    candidate=candidate["id"],
                    window=candidate["window"],
                    shrinkage=candidate["shrinkage"],
                    metric=metric,
                    better="lower" if smaller else "higher",
                    **describe(vals, draws, seed),
                    wins=int((benefit > 1e-10).sum()),
                    ties=int((np.abs(benefit) <= 1e-10).sum()),
                    losses=int((benefit < -1e-10).sum()),
                    per_recording_difference=by_record,
                )
            )
    return comparisons


def write_tables(study, out, draws, seed):
    results = study["results"]
    comparisons = paired_comparisons(results, draws, seed)
    (out / "paired_comparisons.json").write_text(
        json.dumps(comparisons, indent=2, allow_nan=False)
    )
    fields = [
        "kind",
        "reference",
        "candidate",
        "window",
        "shrinkage",
        "metric",
        "better",
        "n_recordings",
        "mean",
        "median",
        "sd",
        "ci95_low",
        "ci95_high",
        "wins",
        "ties",
        "losses",
    ]
    with (out / "paired_comparisons.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in comparisons:
            item = {k: row.get(k) for k in fields}
            item["ci95_low"], item["ci95_high"] = row["ci95"] or (None, None)
            writer.writerow(item)
    fields = [
        "id",
        "window",
        "shrinkage",
        "training_ll",
        "validation_ll",
        "train_validation_gap",
        "forecast_log_skill",
        "forecast_mae_gain",
        "guard_disagreement",
        "fixed_guard_disagreement",
        "guarded_onset_rate",
        "guarded_cooling_rate",
        "fixed_guarded_onset_rate",
        "fixed_guarded_cooling_rate",
        "max_condition_number",
        "min_eigenvalue",
        "mean_abs_correlation",
    ]
    with (out / "configurations.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            stats = r["statistics"]
            row = {k: r[k] for k in ("id", "window", "shrinkage")}
            row.update(
                training_ll=r["training_score"]["equal_recording_mean"],
                validation_ll=stats["observation_ll"]["mean"],
                train_validation_gap=r["train_validation_gap"],
            )
            for name in (
                "forecast_log_skill",
                "forecast_mae_gain",
                "guard_disagreement",
                "fixed_guard_disagreement",
            ):
                row[name] = stats[name]["mean"] if name in stats else None
            for decoder in ("guarded", "fixed_guarded"):
                for name, target in (("onset", "LOAD_RISING"), ("cooling", "COOLING")):
                    row[f"{decoder}_{name}_rate"] = r["summary"]["events"][decoder][
                        target
                    ]["detection_rate"]
            row.update(
                {
                    k: r["covariance"][k]
                    for k in (
                        "max_condition_number",
                        "min_eigenvalue",
                        "mean_abs_correlation",
                    )
                }
            )
            writer.writerow(row)
    return comparisons


def statistical_plots(results, comparisons, out):
    theme()
    windows = sorted({r["window"] for r in results})
    shrinkages = sorted({r["shrinkage"] for r in results})
    by = {(r["window"], r["shrinkage"]): r for r in results}
    ref_window = 30 if 30 in windows else min(windows)
    # Within-window train / held-out likelihood and covariance regularization.
    rows = [by[ref_window, s] for s in shrinkages if (ref_window, s) in by]
    xs = [r["shrinkage"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ax = axes[0, 0]
    ax.plot(
        xs,
        [r["training_score"]["equal_recording_mean"] for r in rows],
        "o-",
        label="Training",
    )
    ax.plot(
        xs,
        [r["statistics"]["observation_ll"]["mean"] for r in rows],
        "o-",
        label="Held-out",
    )
    for r in rows:
        ci = r["statistics"]["observation_ll"]["ci95"]
        if ci:
            ax.vlines(r["shrinkage"], *ci, color=COLORS[1], lw=1.5)
    ax.set(title="Joint feature likelihood", ylabel="Nats / observed row")
    ax.legend()
    axes[0, 1].plot(xs, [r["train_validation_gap"] for r in rows], "o-")
    axes[0, 1].set(
        title="Train minus validation likelihood", ylabel="Nats / observed row"
    )
    axes[1, 0].plot(xs, [r["covariance"]["max_condition_number"] for r in rows], "o-")
    axes[1, 0].set(title="Largest covariance condition number", yscale="log")
    axes[1, 1].plot(xs, [r["covariance"]["mean_abs_correlation"] for r in rows], "o-")
    axes[1, 1].set(title="Mean absolute within-state correlation", ylim=(0, 1))
    for ax in axes.flat:
        ax.set_xlabel("Covariance shrinkage")
        ax.set_xticks(xs)
        ax.grid(True)
    fig.suptitle(f"Shrinkage trade-off | {ref_window} s feature window")
    save(fig, out, "shrinkage_tradeoff.png")

    # Separate windows so the paired intervals never overlap adjacent series.
    ncols = min(4, len(windows))
    nrows = (len(windows) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.6 * ncols, 3.2 * nrows + 0.6),
        sharex=True, sharey=True, squeeze=False, layout="constrained",
    )
    for ax, w in zip(axes.flat, windows):
        effects = sorted(
            (c for c in comparisons if c["kind"] == "shrinkage"
             and c["metric"] == "observation_ll" and c["window"] == w),
            key=lambda c: c["shrinkage"],
        )
        ax.axvline(0, color=PALETTE["muted"], ls="--", lw=1)
        for i, effect in enumerate(effects):
            if effect["ci95"]:
                ax.hlines(i, *effect["ci95"], color=COLORS[0], lw=2)
            ax.scatter(effect["mean"], i, color=COLORS[0], zorder=3)
            ax.text(0.98, i, f'{effect["wins"]}/{len(effect["per_recording_difference"])}',
                    transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=9, color=PALETTE["muted"])
        ax.set(title=f"{w} s", yticks=range(len(effects)),
               yticklabels=[f'{e["shrinkage"]:g}' for e in effects])
        ax.margins(x=0.24, y=0.18)
        ax.tick_params(labelbottom=True)
    for ax in list(axes.flat)[len(windows):]:
        ax.remove()
    fig.suptitle(f"Paired likelihood gain over λ = {max(shrinkages):g}   ·   "
                 "Mean and 95% bootstrap interval   ·   Wins / blocks")
    fig.supxlabel("Held-out gain (nats per observed row)")
    fig.supylabel("Shrinkage λ")
    save(fig, out, "paired_likelihood_gain.png")

    if len(windows) > 1:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
        for ax, key, title in zip(
            axes,
            ("forecast_log_skill", "guard_disagreement", "fixed_guard_disagreement"),
            (
                "Forecast log skill",
                "Guard disagreement (matched)",
                "Guard disagreement (fixed 30 s)",
            ),
        ):
            for i, s in enumerate(shrinkages):
                c = sorted(
                    (
                        r
                        for r in comparisons
                        if r["kind"] == "window"
                        and r["metric"] == key
                        and r["shrinkage"] == s
                    ),
                    key=lambda r: r["window"],
                )
                if not c:
                    continue
                color = COLORS[i % len(COLORS)]
                factor = 100 if "disagreement" in key else 1
                ax.plot(
                    [ref_window] + [r["window"] for r in c],
                    [0] + [factor * r["mean"] for r in c],
                    "o-",
                    color=color,
                    label=f"{s:g}",
                )
                for r in c:
                    if r["ci95"]:
                        ax.vlines(
                            r["window"],
                            *(factor * np.asarray(r["ci95"])),
                            color=color,
                            lw=1,
                        )
            ax.axhline(0, color=PALETTE["muted"], ls="--")
            ax.set(
                title=title,
                xlabel="Feature window (s)",
                ylabel="Difference from reference (pp)"
                if "disagreement" in key
                else "Difference from reference (nats)",
                xticks=windows,
            )
            ax.grid(True)
        if axes[0].get_legend_handles_labels()[0]:
            axes[0].legend(title="Shrinkage")
        fig.suptitle(
            f"Paired window effects relative to {ref_window} s | 95% block bootstrap intervals"
        )
        save(fig, out, "paired_window_effects.png")

    def matrix(value):
        return np.array([
            [value(by[w, s]) if (w, s) in by else np.nan for w in windows]
            for s in shrinkages
        ], dtype=float)

    def heatmap(ax, values, title, digits=2, signed=False):
        finite = values[np.isfinite(values)]
        ax.set(title=title, xticks=range(len(windows)), xticklabels=windows,
               yticks=range(len(shrinkages)), yticklabels=[f"{s:g}" for s in shrinkages],
               xlabel="Feature window (s)", ylabel="Shrinkage λ")
        ax.grid(False)
        if not finite.size:
            ax.text(0.5, 0.5, "No observations", transform=ax.transAxes, ha="center")
            return
        limit = max(abs(finite).max(), 1e-10)
        image = ax.imshow(values, aspect="auto", cmap="PuOr" if signed else "Purples",
                          vmin=-limit if signed else None, vmax=limit if signed else None)
        for i, j in np.ndindex(values.shape):
            v = values[i, j]
            if np.isfinite(v):
                red, green, blue, _ = image.cmap(image.norm(v))
                dark = 0.299 * red + 0.587 * green + 0.114 * blue < 0.52
                ax.text(j, i, f"{v:.{digits}f}", ha="center", va="center",
                        fontsize=9, color="white" if dark else PALETTE["ink"])

    def means(key):
        return matrix(lambda r: r["statistics"].get(key, {}).get("mean", np.nan))

    # Center each column separately because feature distributions change with W.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained")
    train = matrix(lambda r: r["training_score"]["equal_recording_mean"])
    held = means("observation_ll")
    for ax, values, label in zip(axes, (train, held), ("Training", "Held-out")):
        gap = np.nanmax(values, axis=0) - values
        heatmap(ax, gap, label, digits=3)
        for j, i in enumerate(np.nanargmin(gap, axis=0)):
            ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                       fill=False, edgecolor=COLORS[0], lw=2))
    fig.suptitle("Likelihood shortfall from the best fit in each column (nats per row)")
    save(fig, out, "likelihood_optima.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained")
    heatmap(axes[0], means("forecast_log_skill"), "Log skill (nats per prediction)", 3, True)
    heatmap(axes[1], means("forecast_mae_gain"), "Reduction in MAE (°C)", 3, True)
    fig.suptitle("Temperature forecasts relative to persistence   ·   Positive favors HMM")
    save(fig, out, "forecast_skill.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained")
    fixed = means("fixed_guard_disagreement")
    heatmap(axes[0], 100 * (means("guard_disagreement") - fixed),
            "Reduction in disagreement (percentage points)", 2, True)
    heatmap(axes[1], 100 * fixed, "Remaining disagreement (%)")
    fig.suptitle("Effect of fixing the guard window at 30 s")
    save(fig, out, "guard_window_effect.png")



    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, metric, title, ylabel in (
        (
            axes[0, 0],
            "forecast_log_skill",
            "Future temperature log skill",
            "Nats / prediction",
        ),
        (
            axes[0, 1],
            "forecast_mae_gain",
            "Temperature MAE gain over persistence",
            "Degrees C",
        ),
    ):
        means = [r["statistics"].get(metric, {}).get("mean", np.nan) for r in rows]
        ax.plot(xs, means, "o-")
        for r in rows:
            ci = r["statistics"].get(metric, {}).get("ci95")
            if ci:
                ax.vlines(r["shrinkage"], *ci, color=COLORS[0], lw=1.5)
        ax.axhline(0, color=PALETTE["muted"], ls="--", lw=1)
        ax.set(title=title, ylabel=ylabel)
    for i, (metric, label) in enumerate(
        (
            ("guard_disagreement", "Matched window"),
            ("fixed_guard_disagreement", "Fixed 30 s"),
        )
    ):
        ax = axes[1, 0]
        ax.plot(
            xs,
            [100 * r["statistics"][metric]["mean"] for r in rows],
            "o-",
            label=label,
            color=COLORS[i],
        )
        for r in rows:
            ci = r["statistics"][metric]["ci95"]
            if ci:
                ax.vlines(
                    r["shrinkage"], *(100 * np.asarray(ci)), color=COLORS[i], lw=1.5
                )
    axes[1, 0].set(title="Recording-mean guard disagreement", ylabel="Disagreement (%)")
    axes[1, 0].legend()
    ax = axes[1, 1]
    for i, decoder in enumerate(("map", "guarded", "fixed_guarded")):
        for j, target in enumerate(("LOAD_RISING", "COOLING")):
            rates = [
                r["summary"]["events"][decoder][target]["detection_rate"] for r in rows
            ]
            vals = [100 * v if v is not None else np.nan for v in rates]
            ax.plot(
                xs,
                vals,
                marker="o",
                ls=("-", "--")[j],
                color=COLORS[i],
                label=f"{decoder.replace('_', ' ')} / {('onset', 'cooling')[j]}",
            )
    ax.set(title="Fresh event detection", ylabel="Detection rate (%)", ylim=(-3, 103))
    ax.legend(fontsize=8, loc="best")
    for ax in axes.flat:
        ax.set_xlabel("Covariance shrinkage")
        ax.set_xticks(xs)
        ax.grid(True)
    fig.suptitle(
        f"Shrinkage and operational performance | {ref_window} s feature window"
    )
    save(fig, out, "shrinkage_performance.png")

    groups = list(rows[0]["ablation"]["groups"])
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    values = []
    for r in rows:
        row = []
        for group in groups:
            fractions = [
                pair["groups"][group]["fraction_lost"]
                for pair in r["ablation"]["pairs"]
            ]
            valid = [v for v in fractions if v is not None]
            row.append(100 * np.mean(valid) if valid else np.nan)
        values.append(row)
    image = ax.imshow(values, aspect="auto", vmin=0, vmax=100, cmap="Purples")
    ax.set(
        title=f"Grouped emission ablation | {ref_window} s window",
        xticks=range(len(groups)),
        xticklabels=[g.replace("_", " ") for g in groups],
        yticks=range(len(xs)),
        yticklabels=[f"{s:g}" for s in xs],
        ylabel="Shrinkage",
    )
    ax.tick_params(axis="x", labelrotation=25)
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Mean separation lost over adjacent pairs (%)")
    save(fig, out, "grouped_ablation.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", sharey=True)
    for ax, states in zip(axes, (("IDLE", "COOLING"), ("THERMAL_RESPONSE", "THERMAL_STEADY"))):
        full, reduced = [], []
        for r in rows:
            pair = next((p for p in r["ablation"]["pairs"]
                         if set(p["states"]) == set(states)), None)
            distance = pair["distance"] if pair else np.nan
            loss = pair["groups"]["all_thermal"]["distance_loss"] if pair else np.nan
            full.append(distance)
            reduced.append(distance - loss)
        ax.plot(xs, full, "o-", color=COLORS[0], label="All features")
        ax.plot(xs, reduced, "s--", color=COLORS[1], label="Without temperature features")
        ax.fill_between(xs, full, reduced, color=COLORS[0], alpha=0.12)
        ax.set(title=" / ".join(states).replace("_", " "), xlabel="Shrinkage λ",
               xticks=xs, ylim=(0, None))
    axes[0].set_ylabel("Bhattacharyya distance")
    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle(f"Separation lost after removing temperatures and their slopes ({ref_window} s)")
    save(fig, out, "thermal_separation.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", type=Path)
    parser.add_argument("--eval", nargs="+", type=Path)
    parser.add_argument(
        "--csv", type=Path, help="Single labelled synthetic CSV; block holdout"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", type=int, default=WINDOWS)
    parser.add_argument("--shrinkages", nargs="+", type=float, default=SHRINKAGES)
    parser.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--holdout", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--event-limit", type=int, default=120)
    parser.add_argument(
        "--warmup",
        type=int,
        default=COMMON_WARMUP,
        help="Minimum number of initial rows excluded from fit and scoring (default 119)",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=BOOTSTRAP,
        help="Recording-level bootstrap resamples (default 2000)",
    )
    args = parser.parse_args()
    windows, shrinkages, horizons = (
        sorted(set(args.windows)),
        sorted(set(args.shrinkages), reverse=True),
        sorted(set(args.horizons)),
    )
    if (
        min(windows) < 10
        or min(horizons) < 1
        or args.event_limit < 1
        or args.iterations < 1
        or args.warmup < 0
        or args.bootstrap < 100
    ):
        parser.error(
            "Invalid window, horizon, event limit, iteration count, warm-up or bootstrap count"
        )
    if any(not 0 <= s <= 1 for s in shrinkages) or not 0 < args.holdout < 1:
        parser.error("Shrinkages must be in [0,1] and holdout in (0,1)")
    if bool(args.csv) == bool(args.train or args.eval) or (
        not args.csv and not (args.train and args.eval)
    ):
        parser.error("Use either --csv or both --train and --eval")
    args.out.mkdir(parents=True, exist_ok=True)
    start = max(29, max(windows) - 1, args.warmup)
    train_paths, eval_paths = (
        split_synthetic(args.csv, args.out, args.holdout, args.seed, start)
        if args.csv
        else (args.train, args.eval)
    )
    if set(p.resolve() for p in train_paths) & set(p.resolve() for p in eval_paths):
        parser.error("Train and evaluation paths must not overlap")
    if len({p.resolve() for p in train_paths}) != len(train_paths) or len(
        {p.resolve() for p in eval_paths}
    ) != len(eval_paths):
        parser.error("Do not supply the same recording more than once")
    results, paths = [], {}
    fixed_guard_test = [load_omen_csv(p, slope_window_seconds=30) for p in eval_paths]
    study = dict(
        study="1_window_and_shrinkage",
        train=list(map(str, train_paths)),
        evaluation=list(map(str, eval_paths)),
        common_warmup_seconds=start,
        windows=windows,
        shrinkages=shrinkages,
        horizons=horizons,
        iterations=args.iterations,
        seed=args.seed,
        bootstrap_resamples=args.bootstrap,
        fixed_guard_window_seconds=30,
        event_limit_seconds=args.event_limit,
        likelihood_scope="same-window comparisons only; independent suffix sequences, standardized units",
        uncertainty="95% percentile bootstrap over paired evaluation recordings; conditional on fixed split and fitted models; exploratory, not simultaneous confidence intervals",
        results=results,
    )
    for window in windows:
        train = [load_omen_csv(p, slope_window_seconds=window) for p in train_paths]
        test = [load_omen_csv(p, slope_window_seconds=window) for p in eval_paths]
        if any(len(d.features) <= start + max(horizons) for d in train + test):
            raise ValueError(
                "Every recording must exceed common warm-up plus maximum forecast horizon"
            )
        sequences = [d.features[start:] for d in train]
        baselines = {
            (name, h): persistence_scale(
                train, train[0].feature_names.index(name), h, start
            )
            for name in TARGETS
            for h in horizons
        }
        for shrinkage in shrinkages:
            key = f"w{window:03d}_s{shrinkage:g}"
            print(f"Training {key}", flush=True)
            initial = initialize_model(sequences, model_version=key)
            initial.metadata.update(
                slope_window_seconds=window, covariance_shrinkage=shrinkage
            )
            trained = fit(
                initial,
                sequences,
                iterations=args.iterations,
                covariance_shrinkage=shrinkage,
            )
            model = trained.artifact
            model.save(args.out / "models" / f"{key}.npz")
            states = model.states
            records, paths[key] = [], []
            for data, source, fixed_data in zip(test, eval_paths, fixed_guard_test):
                report, m, g, fixed = evaluate(
                    data,
                    model,
                    start,
                    baselines,
                    horizons,
                    args.event_limit,
                    fixed_data,
                )
                if window == 30 and not np.array_equal(g, fixed):
                    raise RuntimeError(
                        "Fixed 30 s guard replay does not match production filter at 30 s"
                    )
                report["csv"] = str(source)
                records.append(report)
                paths[key].append((m, g, fixed))
            train_scores = [
                dict(csv=str(source), **observation_score(x, model))
                for source, x in zip(train_paths, sequences)
            ]
            training_score = dict(
                recordings=train_scores,
                equal_recording_mean=float(
                    np.mean([r["per_observed_row"] for r in train_scores])
                ),
                pooled_per_observed_row=sum(
                    r["total_log_likelihood"] for r in train_scores
                )
                / sum(r["observed_rows"] for r in train_scores),
            )
            if not np.isclose(
                sum(r["total_log_likelihood"] for r in train_scores),
                trained.log_likelihood[-1],
                rtol=1e-7,
                atol=1e-6,
            ):
                raise RuntimeError(
                    "Final forward likelihood differs from trainer report"
                )
            statistics = metric_statistics(records, args.bootstrap, args.seed)
            result = dict(
                id=key,
                window=window,
                shrinkage=shrinkage,
                training_log_likelihood=trained.log_likelihood,
                training_occupancy=trained.occupancy,
                dynamics=dynamics(model),
                recordings=records,
                training_score=training_score,
                statistics=statistics,
                train_validation_gap=training_score["equal_recording_mean"]
                - statistics["observation_ll"]["mean"],
                covariance=covariance_diagnostics(model),
                ablation=grouped_ablation(model),
                summary=summarize(records),
            )
            results.append(result)
            (args.out / "summary.json").write_text(
                json.dumps(study, indent=2, allow_nan=False)
            )
            print(
                f"  held-out LL: {statistics['observation_ll']['mean']:.4f} nats/row | "
                f"guard disagreement: {100 * result['summary']['disagreement']:.2f}%",
                flush=True,
            )
    comparisons = write_tables(study, args.out, args.bootstrap, args.seed)
    study_plots(results, paths, states, args.out, horizons, eval_paths[0].stem, start)
    statistical_plots(results, comparisons, args.out)
    print(f"Saved {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
