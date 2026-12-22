# Data in this repository

| File | Source |
|---|---|
| `../stereo-data/eb/lc/8490.npz`, `../stereo-data/eb/timing_all/8490.npz` | Light curve and eclipse timings from our HI-1 survey, read from the shared folder `stereo-data` next to this repository (or from `STEREO_DATA`; in the public copy, `data/stereo`); made there by `eb/run_lc.py` and `eb/time_all.py`. MD5 of the files used for the paper: a700138a5997c6349153e6c456c641d4 and 5ae1a1e2e9130c7f8f7961675940d0bf |
| `../stereo-data/eb/bad_frames.npz` | Bad camera frames of the survey, used by `eclipse_times.py` |
| `data/gaia/*` | Gaia DR4 datalink, source 3631954882439471104, downloaded 2026-12-20 and 2026-12-21 (epoch astrometry, epoch photometry, RVS epoch parameters and spectra, GSP-Phot) |
| `data/tess/*.fits` | QLP light curves of TIC 115016915, sectors 46 and 91, from MAST |
| `data/results/` | Output of `analysis/` |

Catalog values quoted in the paper, from `gaiadr4.gaia_source`: parallax 4.444 +- 0.040 mas, RUWE 2.11, G = 7.909. TIC Teff = 8027 K (header of the QLP files).

## Order of the analysis

`eclipse_times.py`, `rv_third.py` (also with arguments 25 and 60), `joint_fit.py` (variants through the environment variables in its docstring), `barycenter.py`, `star3_variability.py`, `dynamical_delay.py`, `rv_errors.py`, `lc_fit.py`, `derived.py`, `lc_sensitivity.py`, `bandpass.py`, `beta_route.py`, `photocenter.py`, `triple_spec_run.py` (data, sim, scan, spectra, null, surface, continuum, mass), `abundances.py`, `abundance_checks.py`, `rotation.py`, `asymmetry.py`, `rv_phase.py`, `archival_time.py`, `history.py`, `outer_history.py`, `make_tables.py`, then the figure scripts.

## Open points

- Silicon and sulfur abundances (Section 5.5) have no calibration of their own. Gaia RVS spectra of HD 32115 and HD 37594, analyzed in the same way, would provide one.

- Until 2026-12-21 `roche_lc.py` tested each surface element for eclipses as a whole. The light curve then changed by up to 0.6 per cent (0.1 per cent rms) with the number of elements, and the fit adapted to that noise (chi2 25 at 30 rows of elements, 100 to 130 at 28 and 29). It gave q = 0.16 and a third light of 0.33 +- 0.01. The outline of the star in front is now traced on its potential and the grid follows the neck. The error is 0.06 per cent rms and falls steadily with the grid. The fits give q = 0.19 and a third light of 0.39 +- 0.03 in both sectors.

- The spectra of the pair were first disentangled as one moving spectrum (removed scripts, git history before 2026-12-22), which gave an outer amplitude of 2.3-2.9 au against 1.18 au. The smooth-spline fit of `triple_spec.py` removes the disagreement, also with a single spectrum for the pair (1.2-1.6 au), so it came from the old fit, not from the missing star.
- Sorescu-Surdu et al. (2011) was obtained from the journal's archive, https://www.astro.ro/~roaj/21_2/ (the link in SciX is dead). SciX lists the third author as Popescu, Alexandru; the paper itself says Alexandru Dumitrescu, which we use. The printed epoch 2445281.54279 is read as 2455281.54279; see `analysis/archival_time.py`.
- Prior work on the mass method: Torres et al. (2006, V1061 Cyg), Akar & Basturk (2026, V819 Her). We found no earlier use of variability-induced motion of an eclipsing pair to fit the third star's light together with the orbit, but a search cannot prove that none exists, and the paper claims no priority.
- History of the pair (Section 6.2): `history.py` (stellar ages, initial masses after Yildiz & Dogan 2013, angular momentum) and `uv_check.py` (GALEX FUV 12.80 and 13.23 AB, MAST, both near saturation, against model atmospheres of the three stars).
- `outer_history.py`: outer orbit before mass loss from the pair, and how much the third star could have accreted (Section 6.2).
- Queries of 2026-12-21. Gaia DR4 (ESA archive): no row for this source in `nss_two_body_orbit`, `nss_acceleration_astro`, `nss_vim_fl`, `nss_non_linear_spectro`, `nss_multiplicity`, `nss_multiple_orbits`, `nss_masses`, `nss_resolved_pair` or `rvs_two_body_orbit`; one row in `vari_eclipsing_binary`. High-resolution data: none in the CHARA database, the JMMC log of VLTI, OiDB, Keck (NIRC2, OSIRIS, NIRSPEC, HIRES) or HST (MAST). Not checked: ESO single-telescope data (query service did not answer) and Gemini (login). Separation of the third star from the pair: 3 mas in 2027 April, at most 18 mas (2028 June).
- Third star's abundances (Section 5.5): `synth_lte.py`, `synth_test.py` (run first; calibration on lines of Fossati et al. 2011, in `data/lines/fossati2011.csv`), `abundances.py`, `abundance_checks.py`, with lines from `data/lines/kurucz_846_870.txt` (Kurucz gfhy1200.100, read 2026-12-21). The feature at 868.27 nm is a blend of N I and S I. The line width is not resolved, so v sin i is below about 12 km/s.
