# Paper

The journal class is set in `paper.toml` and described in `.claude/skills/journal/SKILL.md`.

One source, `main.tex`, typeset two ways by three-line wrappers that set `\papermode` before `\input{main}`:

| Wrapper | Output | Layout |
|---|---|---|
| `submit.tex` | `submit.pdf` | the layout the journal wants at submission |
| `preprint.tex` | `preprint.pdf` | close to the published article; this is what goes to arXiv |

Compiling `main.tex` directly gives the submission layout. For classes that have only one layout (MNRAS, A&A, amsart) the two PDFs are the same.

## Build

```bash
cd paper
latexmk -pdf
```

or `python util/build.py` from the repository root, which also reports what the logs say.

## arXiv

```bash
python util/arxiv_zip.py
```

writes `<slug>-arxiv.zip` in the repository root and test-compiles it in a clean directory.

## Figures

Every figure is drawn by a script in `figures/`; the PDFs are committed and the scripts are the record of how they were made.

| Script | Output | Needs |
|---|---|---|
| `make_orbit.py` | `orbit.pdf` | `data/results/joint.npz` |
| `make_spectra.py` | `spectra.pdf` | `triple_spec_spectra.npz`, `triple_spec_scan.json`, `rv_third.csv` |
| `make_astrometry.py` | `astrometry.pdf` | `joint.npz` |
| `make_masses.py` | `masses.pdf` | `joint.npz`, `joint_ta.npz`, `joint_va.npz`, `triple_spec_mass.json` |
| `make_lightcurve.py` | `lightcurve.pdf` | `lc_contact_s91_sp1.npz`, `lc_contact_s46_sp1.npz` |
| `make_history.py` | `history.pdf` | `history.json`, `outer_history.json`, `derived.json`, `joint.npz` |

```bash
uv run python paper/figures/make_orbit.py
```

## References

`references.bib` holds hand-written entries in the ADS style. Check them with `python util/check_citations.py` after every change.
