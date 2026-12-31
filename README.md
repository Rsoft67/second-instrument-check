# second-instrument-check

A model that reads moisture, oil, protein or starch from a near-infrared spectrum is tuned on one spectrometer.
What happens on the next one, and how many samples must be measured again to repair it?

Data: 80 real corn samples, each measured on three instruments (m5, mp5, mp6), 700 wavelengths from 1100 to 2498 nm.
Originally from Cargill, distributed by [Eigenvector Research](https://eigenvector.com/resources/data-sets/). The file is not copied here.

## Result

Typical error (RMSE, in % of the sample) on 25 samples never used, mean of 200 random splits. Model tuned on m5 with 55 samples.

| | moisture | oil | protein | starch |
|---|---|---|---|---|
| Guess the mean every time | 0.38 | 0.18 | 0.50 | 0.82 |
| m5, the instrument used for tuning | 0.01 | 0.06 | 0.11 | 0.19 |
| **mp5, nothing done** | **1.53** | **0.52** | **0.99** | **1.47** |
| mp5, offset from 5 samples | 0.26 | 0.10 | 0.15 | 0.40 |
| mp5, piecewise standardisation from 5 samples | 0.79 | 0.64 | 1.27 | 2.05 |
| mp5, piecewise standardisation from 20 samples | 0.33 | 0.23 | 0.43 | 0.67 |
| mp5, new calibration with 55 samples | 0.14 | 0.10 | 0.15 | 0.38 |

* Moved to a second instrument as it is, the model is worse than always answering the mean, for all four values.
* Nearly all of this error is a constant shift. Measuring five samples on both instruments and correcting the mean difference is as good as a full new calibration for oil and protein, and close for starch.
* Moisture is the exception: 0.26 against 0.14. The very low 0.01 on m5 does not survive a change of instrument.
* The more flexible correction needs many more samples. With five it adds noise.
* mp6 gives the same picture (`results.json`).

## Limits

One product, 80 samples, instruments of the same family, one laboratory. The piecewise version is a plain one (window of 7 wavelengths, small fixed ridge); a tuned one may do better. No drift over time, no temperature change.

## Run

```
pip install numpy scipy pytest
# download corn.mat from the Eigenvector page above
python trial.py corn.mat     # about 2.5 minutes
pytest
```
