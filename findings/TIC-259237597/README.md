# TIC 259237597

**A 2.528-day eclipsing binary as the likely companion of the oscillating red giant TIC 259237597**  
Sepehr Karimi

[Paper](output/pdf/TIC_259237597.pdf) · [Figures](figures/) · [Data guide](data/README.md) · [Timing tables](tables/README.md) · [LaTeX](paper/paper.tex) · [Citation](CITATION.cff) · [Licences](LICENSE.md)

[Tey et al.](https://doi.org/10.5281/zenodo.7411579) catalogued the eclipse signal. We propose that the pair producing it supplies the unseen mass in the giant’s 418-day Gaia orbit. This **candidate association** rests chiefly on how well the giant’s orbit predicts primary eclipses in successive sets of public TESS images withheld within the project.

## Predictions made before each test

| New sectors | Primaries | Test | Three bodies | Delay using Gaia | Free delay |
| --- | ---: | --- | ---: | ---: | ---: |
| 8 | 69 | Curvature χ², 6 degrees of freedom | 3.99 | 53.71 | — |
| 28 | 258 | Median absolute error | 81.5 s | 241.0 s | — |
| 4 | 33 | Median absolute error | 69.0 s | 207.2 s | 66.6 s |

Only the first test fits an epoch and slope on the new times. The three-body calculation includes light travel and changes in conjunction time. The Gaia delay column uses integrated propagation alone, a fixed Keplerian delay and a fit penalised by the Gaia covariance, respectively.

**The timing rival is competitive.** Fitting a free delay ellipse to the 72 training primaries gave **85.0 s** on the 28 sectors in a retrospective comparison. It matched the advance three-body forecast in the final four, which chiefly test the absolute clock. That last free fit favours eccentricity 0.83 and periastron angle 233°, inconsistent with Gaia’s 0.59 and 282°.

![Cumulative absolute primary timing errors in the two absolute tests](figures/timing.png)

The plot stops at 500 s. All events enter the medians, including four three-body and 21 fixed-delay errors beyond that limit in the upper panel.

## What remains uncertain

The giant and pair masses of **1.62 (+0.13, −0.12)** and **1.85 (+0.08, −0.07)** solar masses assume a common orbit, near-aligned prograde geometry and the adopted timing errors. A timing bias coherent with the outer orbit could substantially widen these intervals.

After excluding two image disturbances, secondaries in seven retrospectively selected sectors retain an unexplained **590 ± 172 s** lag relative to the others. The error is local to that selection. Omitting all 64 selected secondaries lowers the mass medians by about 0.03 and 0.02 solar masses in a separate reweighting. Changing extraction shifts the giant median by 0.088 solar masses.

No individual velocity of the eclipsing star is secure. A reproducible departure from antiphase would challenge the link. A tuned blend can approximate the predicted velocities, so agreement still warrants relative astrometry. [The simulated visits](data/README.md#other-figure-inputs-and-simulations) show how differential calibration affects this test.

## Reproduce

Use Python 3.13 and a C99 compiler named `cc`. From the extracted root run

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The second command works offline. It checks the manifest, scores forecasts, refits the free delay, integrates the orbits, reweights masses and repeats the sector search. Use `--no-compiler` to skip C integration. The [data guide](data/README.md) distinguishes the replay from upstream image reduction and fitting.

To rebuild the figures and PDF in a working copy, install `requirements-build.txt` and run `python reproduce.py --build`. This requires Tectonic 0.17 with a cached bundle containing MNRAS 3.0 and New TX. Use `--skip-hashes` only after deliberate changes.

## Citation, credit and reuse

Please cite Sepehr Karimi (2026), [*A 2.528-day eclipsing binary as the likely companion of the oscillating red giant TIC 259237597*](output/pdf/TIC_259237597.pdf). [CITATION.cff](CITATION.cff) identifies the accompanying manuscript as the preferred citation.

Karimi directed the search, prioritised this candidate and requested critical tests. OpenAI Codex agents identified the candidate, designed and ran the analysis, checked the results and wrote the code and text. The agent reviews provide no independent human verification.

Credit NASA TESS via STScI/MAST and ESA/Gaia/DPAC. See [inputs](data/inputs.csv), [references](paper/sources.csv) and [archive credits](data/README.md#archive-inputs-and-credit).

© 2026 Sepehr Karimi. To the extent rights are held, the paper, figures, prose and original derived data and tables are [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Original code and scripts are [MIT](LICENSES/MIT.txt). Third-party terms and notices remain in force. See the [scope and attribution guide](LICENSE.md).
