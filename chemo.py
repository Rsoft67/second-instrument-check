"""Partial least squares and three simple ways to move a model to a second instrument."""
import numpy as np


def load(path):
    """Read corn.mat (Eigenvector archive): spectra on three instruments and four reference values."""
    from scipy.io import loadmat

    mat = loadmat(path)
    value = lambda name: np.asarray(mat[name][0, 0]["data"], float)
    spectra = {name: value(name + "spec") for name in ("m5", "mp5", "mp6")}
    return spectra, value("propvals"), ["moisture", "oil", "protein", "starch"]


def snv(x):
    """Standard normal variate: each spectrum gets mean 0 and spread 1."""
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)


class PLS:
    """PLS1 (NIPALS). `coef[k]` holds the regression with k + 1 components."""

    def __init__(self, x, y, components):
        self.mx, self.my = x.mean(0), y.mean()
        x, y = x - self.mx, y - self.my
        w, p, q, self.coef = [], [], [], []
        for _ in range(components):
            weight = x.T @ y
            weight /= np.linalg.norm(weight)
            score = x @ weight
            size = score @ score
            load_x, load_y = x.T @ score / size, y @ score / size
            x, y = x - np.outer(score, load_x), y - score * load_y
            w.append(weight), p.append(load_x), q.append(load_y)
            wm, pm = np.array(w).T, np.array(p).T
            self.coef.append(wm @ np.linalg.solve(pm.T @ wm, np.array(q)))

    def predict(self, x, components):
        return self.my + (x - self.mx) @ self.coef[components - 1]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def choose(x, y, most, rng, folds=5):
    """Smallest number of components whose cross-validated error is within 2 % of the best."""
    fold = rng.permutation(len(y)) % folds
    error = np.zeros(most)
    for f in range(folds):
        model = PLS(x[fold != f], y[fold != f], most)
        for k in range(most):
            error[k] += np.sum((model.predict(x[fold == f], k + 1) - y[fold == f]) ** 2)
    error = np.sqrt(error / len(y))
    return int(np.argmax(error <= error.min() * 1.02)) + 1


def spread(x, n):
    """Kennard-Stone: n samples that cover the calibration set, chosen from spectra only."""
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    chosen = list(np.unravel_index(d.argmax(), d.shape))
    while len(chosen) < n:
        rest = [i for i in range(len(x)) if i not in chosen]
        chosen.append(rest[int(d[np.ix_(rest, chosen)].min(1).argmax())])
    return np.array(chosen[:n])


def offset_transfer(second, first):
    """Add the mean difference between the instruments, wavelength by wavelength."""
    shift = (first - second).mean(0)
    return lambda x: x + shift


def piecewise_transfer(second, first, half=3, ridge=1e-4):
    """Piecewise direct standardisation: rebuild each wavelength from its neighbours."""
    m2, m1 = second.mean(0), first.mean(0)
    a, b = second - m2, first - m1
    size = a.shape[1]
    matrix = np.zeros((size, size))
    for j in range(size):
        s = slice(max(0, j - half), min(size, j + half + 1))
        g = a[:, s].T @ a[:, s]
        g += np.eye(len(g)) * ridge * np.trace(g) / len(g)
        matrix[s, j] = np.linalg.solve(g, a[:, s].T @ b[:, j])
    return lambda x: m1 + (x - m2) @ matrix
