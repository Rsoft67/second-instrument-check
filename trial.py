"""How wrong is a calibration on a second spectrometer, and how many samples repair it?"""
import json, sys
import numpy as np
from chemo import PLS, choose, load, offset_transfer, piecewise_transfer, rmse, snv, spread

MOST, REPEATS, NUMBERS = 15, 200, (3, 5, 8, 12, 20)


def main(path):
    spectra, values, names = load(path)
    out = {}
    for col, name in enumerate(names):
        y = values[:, col]
        rows = {}
        used = []
        for seed in range(REPEATS):
            rng = np.random.default_rng(seed)
            order = rng.permutation(80)
            cal, test = order[:55], order[55:]
            x = spectra["m5"]
            k = choose(x[cal], y[cal], MOST, rng)
            used.append(k)
            model = PLS(x[cal], y[cal], k)
            add = lambda key, e: rows.setdefault(key, []).append(e)
            add("guess the mean", rmse(np.full(25, y[cal].mean()), y[test]))
            add("m5 same instrument", rmse(model.predict(x[test], k), y[test]))
            ks = choose(snv(x[cal]), y[cal], MOST, np.random.default_rng(seed))
            ms = PLS(snv(x[cal]), y[cal], ks)
            add("m5 same instrument, SNV", rmse(ms.predict(snv(x[test]), ks), y[test]))
            for other in ("mp5", "mp6"):
                z = spectra[other]
                raw = model.predict(z[test], k)
                add(f"{other} nothing done", rmse(raw, y[test]))
                add(f"{other} bias", float(np.mean(raw - y[test])))
                add(f"{other} SNV only", rmse(ms.predict(snv(z[test]), ks), y[test]))
                ko = choose(z[cal], y[cal], MOST, np.random.default_rng(seed))
                add(f"{other} new calibration, 55 samples", rmse(PLS(z[cal], y[cal], ko).predict(z[test], ko), y[test]))
                for n in NUMBERS:
                    s = cal[spread(x[cal], n)]
                    for label, how in (("offset", offset_transfer), ("piecewise", piecewise_transfer)):
                        move = how(z[s], x[s])
                        add(f"{other} {label} {n}", rmse(model.predict(move(z[test]), k), y[test]))
                    kn = min(3, n - 2)
                    add(f"{other} own small model {n}", rmse(PLS(z[s], y[s], kn).predict(z[test], kn), y[test]))
        out[name] = {"components": float(np.median(used)), "spread": float(y.std()),
                     **{key: round(float(np.mean(v)), 4) for key, v in rows.items()}}
    json.dump(out, open("results.json", "w"), indent=1)
    keys = list(next(iter(out.values())))
    for key in keys:
        print(f"{key:38s}", *(f"{out[n][key]:9.3f}" for n in names))


if __name__ == "__main__":
    main(sys.argv[1])
