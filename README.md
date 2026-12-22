# The masses of the triple star HIP 65590 (LU Vir)

Manuscript, analysis code, data and fit results for a paper on HIP 65590: an eclipsing contact binary (P = 0.492 d) with a third star on a 3.4 yr orbit. The masses come from STEREO eclipse times, Gaia DR4 epoch velocities and epoch astrometry, with no assumed mass for the eclipsing pair.

| Path | Contents |
|---|---|
| `paper/` | The manuscript, the compiled PDFs (`preprint.pdf`, `submit.pdf`) and one script per figure |
| `analysis/` | The fits, the light-curve model and the spectral analysis |
| `data/` | STEREO, Gaia DR4 and TESS input data, the line list, and the results of the fits (`data/results/`) |
| `research/data-sources.md` | Where each file comes from, and the order of the analysis |

## Running it

Run the scripts from the repository root with [uv](https://docs.astral.sh/uv/), for example:

```bash
uv run python analysis/outer_history.py
uv run python paper/figures/make_masses.py
```

Everything the fits read is in `data/`. `data/stereo/` holds the STEREO light curve of this star (star 8490 of our survey), the list of bad camera frames of the survey, and the eclipse times. `analysis/eclipse_times.py` measures the eclipse times again from the light curve and compares them with the stored ones. The light curve itself comes from the public level-0 images of the Heliospheric Imagers, and the photometry of the images is not part of this repository. `analysis/uv_check.py` downloads model atmospheres from STScI.

The long fits (`joint_fit.py`, `lc_fit.py`, `triple_spec_run.py`) overwrite their results in `data/results/`. The order of the analysis is in `research/data-sources.md`.

Build the paper with `cd paper && latexmk -pdf`.

This is a snapshot of a working repository.

## License

MIT, see [LICENSE](LICENSE). The Gaia, TESS and Kurucz data and the lines of Fossati et al. (2011) come from their own sources and keep the terms of those sources.
