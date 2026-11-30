"""Self-contained, training-only moment estimator for the reserve-pool seed."""

import numpy as np


def _protocol_statistics(data):
    """Estimate robust train/recovery moments, as in param_est1.py.

    Kept local because EDGAR executes serialized estimator source in isolation.
    """
    release = np.atleast_2d(np.asarray(data["release"], dtype=float))
    time = np.atleast_2d(np.asarray(data["time"], dtype=float))
    if release.shape != time.shape:
        raise ValueError("release and time must have matching shapes")
    protocols, first, probabilities, fractions, intervals = [], [], [], [], []
    paired, plateaus = [], []
    for i, (r, t) in enumerate(zip(release, time)):
        valid = np.isfinite(r) & np.isfinite(t) & (r >= 0.0)
        if "_observation_index" in data:
            valid &= np.atleast_2d(data["_observation_index"])[i] >= 0
        protocols.append((r, t, valid))
        if not r.size or not valid[0] or r[0] <= 0.0:
            continue
        first.append(r[0])
        end = 1
        if r.size > 1 and valid[1] and t[1] > t[0]:
            isi = t[1] - t[0]
            while (
                end < r.size
                and valid[end]
                and 0.0 < (t[end] - t[end - 1]) <= max(60.0, 1.5 * isi)
            ):
                end += 1
            intervals.append(float(np.median(np.diff(t[:end]))))
            if isi <= 60.0:
                paired.append((r[1] / r[0], isi))
                p = 1.0 - r[1] / r[0]
                early = r[: min(end, 6)]
                if early.size >= 4 and np.ptp(early[:-1]) > 0.05 * r[0]:
                    slope = np.polyfit(early[:-1], early[1:], 1)[0]
                    p = max(p, 1.0 - slope)
                probabilities.append(float(np.clip(p, 0.1, 0.9)))
            if end >= 6 and isi <= 60.0:
                plateaus.append(float(np.median(r[end - 3 : end]) / r[0]))
                cumulative = np.cumsum(r[:end])
                tail = max(2, end // 2)
                intercept = np.polyfit(t[tail:end] - t[0], cumulative[tail:], 1)[1]
                if intercept > r[0]:
                    fractions.append(float(np.clip(r[0] / intercept, 0.15, 0.85)))
    r0 = float(np.median(first)) if first else 3.25
    pf = float(np.median(probabilities)) if probabilities else 0.6
    fraction = float(np.median(fractions)) if fractions else 0.5
    isi = float(np.median(intervals)) if intervals else 20.0
    recovery = []
    for r, t, valid in protocols:
        rates = []
        for j in range(2, r.size):
            if not np.all(valid[j - 2 : j + 1]):
                continue
            previous, gap = t[j - 1] - t[j - 2], t[j] - t[j - 1]
            if previous <= 0.0 or gap < 3.0 * previous:
                continue
            depleted = (1.0 - pf) * r[j - 1]
            if depleted < r[j] < r0:
                rates.append(-np.log((r0 - r[j]) / (r0 - depleted)) / gap)
        if rates:
            recovery.append(np.median(rates))
    rate = float(np.median(recovery)) if recovery else 0.0015
    excess = float(np.median([p - (1.0 - pf) for p, _ in paired])) if paired else 0.1
    pair_isi = float(np.median([dt for _, dt in paired])) if paired else isi
    plateau = float(np.median(plateaus)) if plateaus else 0.1
    return (
        r0,
        pf,
        fraction,
        isi,
        float(np.clip(rate, 1e-5, 0.05)),
        max(excess, 0.01),
        pair_isi,
        plateau,
    )


def parameter_estimator(data) -> dict[str, float]:
    """Initialize from depletion regression, cumulative release and gap recovery.

    Basal priming/unpriming sum to the effective recovery rate, partitioned by
    the accessible-pool estimate. Capacity corrects for finite equilibration
    from fixed TS=2. Reserve size, supply partition and calcium lifetime remain
    priors, not separately identifiable measurements. No rollout/optimization.
    """
    r0, pf, fraction, isi, recovery, excess, pair_isi, plateau = _protocol_statistics(
        data
    )
    equilibration = np.asarray(data.get("_equilibration_time", 30000.0), dtype=float)
    equilibration = equilibration[np.isfinite(equilibration) & (equilibration >= 0.0)]
    duration = float(np.median(equilibration)) if equilibration.size else 30000.0
    steps = max(0, int(round(duration / 0.1)))
    residual = (1.0 - 0.1 * recovery) ** steps
    capacity = (r0 / pf - 2.0 * residual) / max(fraction * (1.0 - residual), 1e-3)
    capacity = float(np.clip(capacity, 2.0, 1e5))  # Initial LS = N-2 >= 0.
    reserve_ratio = 0.8
    ca_decay = float(np.clip(1.0 / (4.0 * isi), 1e-4, 0.05))
    odds = fraction / (1.0 - fraction)
    transfer = 0.5 * excess * odds * np.exp(min(ca_decay * pair_isi, 5.0))
    priming = 0.5 * excess * odds / max(-np.expm1(-ca_decay * pair_isi), 0.05)
    return {
        "N": capacity,
        "Pf": pf,
        "b2": float(recovery * (1.0 - fraction)),
        "b3": ca_decay,
        "k": float(np.clip(transfer, 0.005, 0.8)),
        "NRPoverN": reserve_ratio,
        # J11 = k5*(target-RP)/target: k5/target is the relaxation rate.
        "k5": float(reserve_ratio * capacity * recovery * plateau),
        "deltaca": 0.1,
        "cadecay": ca_decay,
        "k2rest": float(recovery * fraction),
        # J1 is an absolute supply flux, unlike model1's ES*k1.
        "k1rest": float(capacity * recovery * 0.2),
        "s1": float(np.clip(r0 * plateau / pf, 0.005, 10.0)),
        "s2": float(np.clip(priming, 0.005, 0.8)),
    }
