"""Synthetic behavioural-indicator generator for problem-gambling risk scoring.

Produces daily time series for N synthetic players across six behavioural
indicators informed by the item content of the Problem Gambling Severity
Index (PGSI): session frequency, session duration, stake escalation,
loss-chasing (re-deposits after a loss), late-night play share, and
self-exclusion/cool-off attempts. Half of the players are generated with a
rising-risk trend, half with a stable/normal profile.

All data is 100% synthetic. No real player records are used or required.
"""

import argparse
import numpy as np
import pandas as pd

N_DAYS = 90
INDICATORS = [
    "session_frequency",
    "session_duration_min",
    "stake_escalation",
    "loss_chasing",
    "late_night_share",
    "cooloff_attempts",
]


def _player_series(rng: np.random.Generator, propensity: float) -> dict:
    """propensity in [0, 1]: continuous latent risk level driving the trend."""
    t = np.arange(N_DAYS)
    trend = propensity * (t / N_DAYS)
    noise_scale = 1.6

    base = {
        "session_frequency": 1.5 + 2.5 * trend,
        "session_duration_min": 25 + 60 * trend,
        "stake_escalation": 0.0 + 0.8 * trend,
        "loss_chasing": 0.1 + 0.5 * trend,
        "late_night_share": 0.1 + 0.35 * trend,
        "cooloff_attempts": 0.02 + 0.12 * trend,
    }

    series = {}
    for name, signal in base.items():
        sigma = 0.18 * (np.std(signal) + 0.05) + 0.05
        noisy = signal + rng.normal(0, sigma * noise_scale, size=N_DAYS)
        series[name] = np.clip(noisy, 0, None)
    return series


def generate(n_players: int, seed: int, label_flip: float = 0.16) -> pd.DataFrame:
    """Generate synthetic players.

    Each player gets a continuous latent risk propensity (Beta(2, 2), so
    most players sit near the middle rather than at the extremes). The
    binary risk_label is thresholded from that propensity, then a fraction
    of labels is flipped at random: this is the generator's built-in class
    overlap and caps the best possible accuracy at roughly (1 - label_flip),
    independent of any modelling choice downstream.
    """
    rng = np.random.default_rng(seed)
    rows = []
    propensities = rng.beta(2.0, 2.0, n_players)
    true_labels = (propensities > 0.5).astype(int)
    flips = rng.random(n_players) < label_flip
    observed_labels = np.where(flips, 1 - true_labels, true_labels)

    for pid in range(n_players):
        series = _player_series(rng, propensities[pid])
        label = int(observed_labels[pid])
        for day in range(N_DAYS):
            row = {"player_id": pid, "day": day, "risk_label": label}
            for name in INDICATORS:
                row[name] = series[name][day]
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-flip", type=float, default=0.16)
    parser.add_argument("--out", default="synthetic_players.csv")
    args = parser.parse_args()

    df = generate(args.players, args.seed, args.label_flip)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows for {args.players} players to {args.out}")


if __name__ == "__main__":
    main()
