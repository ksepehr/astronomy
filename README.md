# Astronomy

Observational astronomy by [Sepehr Karimi](https://github.com/ksepehr). Each study includes the paper, measurements and code to test the result.

## TIC 259237597 · The Eclipse Clock

**Can the motion of a red giant tell us when two faint stars will eclipse each other?**

[![Watch The Eclipse Clock — the full 9-minute, 57-second film about TIC 259237597](media/the-eclipse-clock.jpg)](https://ksepehr.github.io/astronomy/)

**[▶ Watch the full story · 9:57](https://ksepehr.github.io/astronomy/)** · [Interactive field notes](https://ksepehr.github.io/astronomy/#fieldnotes) · [Transcript](https://ksepehr.github.io/astronomy/#transcript) · [Download HD with captions](https://github.com/ksepehr/astronomy/releases/download/tic-259237597-v1/The-Eclipse-Clock-Full-Story-HD.mp4)

Gaia measured a red giant moving around an unseen companion every 418 days. In the same patch of sky, TESS recorded a dip in brightness every 2.528 days. [Tey and colleagues](https://doi.org/10.5281/zenodo.7411579) had already catalogued those dips. Our finding concerns **what connects the two clocks**.

If the eclipsing pair orbits the giant, the distance its light travels changes as it moves. The giant’s gravity also changes when the eclipses happen. We used the giant’s orbit to predict eclipse times, then checked those predictions against TESS observations held back from the analysis.

Across **258 primary eclipses**, the median absolute timing error was **81.5 seconds** when we included both effects, compared with **241 seconds** for light travel alone along the fixed Gaia orbit.

**How strong is the case?** The pair is a likely companion, and the triple remains a candidate. A model free to choose a different orbit did just as well on the final 33 eclipses, but its orbit disagrees with Gaia. Spectroscopy could test whether the pair and giant move in opposite directions around a common centre of mass.

[**Read the paper (PDF)**](findings/TIC-259237597/output/pdf/TIC_259237597.pdf) · [Examine the timing tests](findings/TIC-259237597/#predictions-made-before-each-test) · [Reproduce the analysis](findings/TIC-259237597/#reproduce) · [Download the study](https://github.com/ksepehr/astronomy/releases/download/tic-259237597-v1/TIC_259237597_GitHub.zip)

### Citation and credits

Karimi, S. (2026). [*A 2.528-day eclipsing binary as the likely companion of the oscillating red giant TIC 259237597*](findings/TIC-259237597/output/pdf/TIC_259237597.pdf). Research manuscript, [version 1](https://github.com/ksepehr/astronomy/releases/tag/tic-259237597-v1). [Citation metadata](CITATION.cff)

Sepehr Karimi directed the search, prioritised this candidate and requested critical tests. OpenAI Codex agents identified the proposed association, designed and ran the analysis, checked the results and wrote the code and text. These checks provide no independent human verification.

Observations from NASA TESS via STScI/MAST and ESA/Gaia/DPAC. [Data sources and acknowledgements](findings/TIC-259237597/data/README.md#archive-inputs-and-credit) · [Reuse terms](findings/TIC-259237597/LICENSE.md) for the study (CC BY 4.0 for original text, figures and derived data, MIT for original code).
