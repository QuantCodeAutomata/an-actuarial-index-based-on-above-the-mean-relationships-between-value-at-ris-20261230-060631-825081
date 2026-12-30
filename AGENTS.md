# Guide for coding agents and contributors

Replication of Papayiannis and Psarrakos, *An actuarial index based on above the mean relationships
between Value at Risk and Expected Shortfall* (arXiv:2507.13562v3).

## Layout

- `src/`: flat library modules (distributions, theta-index, estimators, allocation, threshold analysis,
  reporting); `src/config.py` holds all parameters.
- `exp/`: `exp1` to `exp5`, one script per experiment.
- `data/`: `data_loader.py` (Danish fire losses from CASdatasets, cached in the system temporary
  directory) and `generate_synthetic.py` (random samples).
- `tests/`: pytest tests. `results/`: metric tables, static figures and `RESULTS.md`.

## Commands

```bash
pip install -r requirements.txt
python -m pytest
python -m exp.exp1   # likewise exp2 to exp5; each runs the full configuration
./reproduce.sh       # tests and all experiments
```

No test is marked `market_data`, so `python -m pytest -m "not market_data"` runs the whole suite. The
Danish data tests and `exp.exp5` need network access on first use.

## Conventions

- Parameters only in `src/config.py`, each with its meaning and source.
- Data only through `data/`; downloaded data is never committed.
- No API keys are needed. Any key added later belongs in an uncommitted `.env`.
- Unit tests use synthetic inputs or the Danish losses and check properties stated in the paper.
- A rerun overwrites the files in `results/`; the numbers and verdicts in `results/RESULTS.md` must then
  be checked against the new files and updated by hand.
