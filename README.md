# The masses of the triple star HIP 65590 (LU Vir)

Manuscript, analysis code, data and fit results for a paper on HIP 65590: an eclipsing contact binary (P = 0.492 d) with a third star on a 3.4 yr orbit. The masses come from STEREO eclipse times, Gaia DR4 epoch velocities and epoch astrometry, with no assumed mass for the eclipsing pair.

| Path | Contents |
|---|---|
| `paper/` | The manuscript, the compiled PDFs (`preprint.pdf`, `submit.pdf`) and one script per figure |
| `analysis/` | The fits, the light-curve model and the spectral analysis |
| `data/` | Gaia DR4 and TESS input data, the line list, and the results of the fits (`data/results/`) |
| `research/data-sources.md` | Where each file comes from, and the order of the analysis |

## Running it

Run the scripts from the repository root with [uv](https://docs.astral.sh/uv/), for example:

```bash
uv run python analysis/outer_history.py
uv run python paper/figures/make_masses.py
```

**Not included:** the STEREO light curve and eclipse timings of this star. They belong to a separate survey data set, which is not public. The scripts that use them (`joint_fit.py`, `derived.py`, `asymmetry.py`, `rv_phase.py`, `make_orbit.py`, `make_astrometry.py`) stop without them. They look for them in `../stereo-data`, or in the folder named by `STEREO_DATA`. The posterior samples of every fit are in `data/results/`.

Build the paper with `cd paper && latexmk -pdf`.

This is a snapshot of a working repository.
