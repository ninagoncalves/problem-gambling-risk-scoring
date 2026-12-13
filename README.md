# Synthetic Problem-Gambling Risk Scoring

A demonstration machine-learning pipeline for early risk detection from
PGSI-informed behavioural proxies. See [ninagoncalves.com](https://ninagoncalves.com) for background.

Six behavioural indicators, derived from the item content of the Problem
Gambling Severity Index (PGSI), are simulated as daily series for 1,500
synthetic players: session frequency, session duration, stake escalation,
loss-chasing, late-night play share, and cool-off/self-exclusion attempts.
A logistic regression then separates risk-labelled players from
normal-labelled ones using two features per indicator (mean level and
linear trend slope). Trend features carry more separating signal than
mean levels.

The data are 100% synthetic. Class overlap is a deliberate setting of the
generator (`--label-flip`, default 0.16): some players are labelled against
their underlying latent risk propensity, which caps the best achievable
accuracy regardless of model choice. These figures describe the pipeline,
not real-world detection, and the model is not a diagnostic tool.

## Results

Held-out test set of 450 synthetic players (seed 42).

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.818 | 0.815 | 0.822 | 0.819 | 0.851 |

## Reproduce

```bash
pip install numpy pandas scikit-learn
python generator.py --players 1500 --seed 42 --out synthetic_players.csv
python train.py --data synthetic_players.csv --seed 42 --test-size 450
```

## Files

- `generator.py` — synthetic player/indicator generator
- `train.py` — feature extraction (mean + trend slope per indicator) and logistic regression
- `synthetic_players.csv` — generated dataset (seed 42, 1500 players, 90 days)

## Limitations

- Synthetic data only. No real player records are used or required.
- Any real-world use of a risk model built this way would need clinical
  validation against an established instrument, plus regulatory, ethical
  and fairness review.
- Results do not transfer to real players.

## License

Code: MIT (see `LICENSE`). Dataset: CC-BY-4.0 (see `DATA_LICENSE`).

## Author

Nina Gonçalves ([ORCID](https://orcid.org/0009-0003-8479-8370)) — pen name. iGaming content specialist and data analyst.
