# The theta-index: relationships between Value at Risk and Expected Shortfall above the mean

Replication of the numerical and empirical parts of:

> Georgios I. Papayiannis and Georgios Psarrakos, *An actuarial index based on above the mean
> relationships between Value at Risk and Expected Shortfall* (2026), arXiv:2507.13562v3.
> <https://arxiv.org/abs/2507.13562>

The theta-index is theta_p(X) = (1-p) (ES_p(X) - VaR_p(X)) / (VaR_p(X) - E[X]), defined at levels p
where VaR_p(X) exceeds the mean.

## Experiments

| Script | Content | Paper |
|---|---|---|
| `exp.exp1` | Closed forms for nine loss families, table values, theta-ordering, ES ratios | Sections 3 and 6, Table 1, Figures 1-3 |
| `exp.exp2` | Plug-in and kernel estimators, consistency, integral representations | Section 3, Theorems 1-2 |
| `exp.exp3` | Euler risk contributions and the coherent FES upper bound | Section 4 |
| `exp.exp4` | GPD characterisation, decay rate, ratio bounds, curvature regimes | Sections 3 and 5 |
| `exp.exp5` | Danish fire insurance losses | Section 7, Figures 4-7 |

Numbers, verdicts, deviations and items not reproduced are in [results/RESULTS.md](results/RESULTS.md).

## Data

No market data or API keys are needed. Experiments 1-4 use closed forms and seeded simulations.
Experiment 5 uses the `danishuni` losses of the R package
[CASdatasets](https://github.com/dutangc/CASdatasets): `data/data_loader.py` downloads the file at a
pinned commit and caches it in the system temporary directory, so the first run needs network access.

## Usage

Python 3.12 or later. Run from the repository root:

```bash
pip install -r requirements.txt
python -m pytest
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
```

`./reproduce.sh` runs the same commands. Each experiment writes its tables and figures to `results/`.
All parameters are in `src/config.py`.

## Layout

- `src/` - distributions, theta-index, estimators, allocation and threshold analysis
- `exp/` - experiment scripts
- `data/` - Danish data loader and random sample generators
- `tests/` - pytest tests
- `results/` - metric tables, figures and `RESULTS.md`
