"""Analytic template for the MG deviation P_MG/P_GR - 1."""
import json
import warnings
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .background import Background
from .horndeski import Horndeski

# Distributed with the package
COEFFICIENTS_PATH = Path(__file__).parent / 'coefficients.json'
ERROR_MAP_PATH = Path(__file__).parent / 'error_map.npz'

COEFFICIENT_FIELDS = ('A', 's', 'L', 'parametrization', 'model_name')


class TemplateWarning(UserWarning):
    """The template may not be reliable for the requested model."""


def tanh_kB_L(k, kB, kJ, A, L, s):
    """tanh_kB written as large-scale level L (k << kB) plus a step of height 2A (a = A, b = L + A)."""
    return L + A * (np.tanh(2 * np.log10(s * k / kB)) + 1)


@dataclass
class ErrorMap:
    """Relative error of the template against hi_class on the fit grid, interpolated linearly in
    (w0, wa, log10 cK, cB). NaN marks the models that hi_class finds unstable."""
    w0: np.ndarray
    wa: np.ndarray
    ck: np.ndarray
    cb: np.ndarray
    error: np.ndarray         # shape (len(w0), len(wa), len(ck), len(cb))
    k_min: float              # lower k limit of the errors [h/Mpc]

    @classmethod
    def load(cls, path=None):
        with np.load(path or ERROR_MAP_PATH) as d:
            return cls(d['w0'], d['wa'], d['ck'], d['cb'], d['error'], float(d['k_min']))

    def save(self, path=None):
        np.savez_compressed(path or ERROR_MAP_PATH, w0=self.w0, wa=self.wa, ck=self.ck, cb=self.cb,
                            error=self.error, k_min=self.k_min)

    @property
    def ranges(self):
        return {name: (getattr(self, name).min(), getattr(self, name).max()) for name in ('ck', 'cb', 'w0', 'wa')}

    def outside(self, ck, cb, w0, wa):
        """Names of the parameters outside the fitted range."""
        values = {'ck': ck, 'cb': cb, 'w0': w0, 'wa': wa}
        return [name for name, (lo, hi) in self.ranges.items() if not lo <= values[name] <= hi]

    @cached_property
    def _interpolator(self):
        return RegularGridInterpolator((self.w0, self.wa, np.log10(self.ck), self.cb), self.error)

    def __call__(self, ck, cb, w0, wa):
        """Relative error expected at (ck, cb, w0, wa): NaN outside the range or next to unstable models."""
        if self.outside(ck, cb, w0, wa):
            return np.nan
        return float(self._interpolator([w0, wa, np.log10(ck), cb])[0])


@dataclass
class GlobalTemplate:
    """y = L + A [tanh(2 log10(s k / kB)) + 1] with 6 coefficients valid for any (w0, wa):
        A = m_A cB + y0_A,   s = m_s cB + y0_s,   L = l1 (1 + w0) + l2 wa  (L = 0 in LCDM)
    """
    A: dict                   # {'m': (value, error), 'y0': (value, error)}
    s: dict                   # {'m': (value, error), 'y0': (value, error)}
    L: dict                   # {'l1': (value, error), 'l2': (value, error)}
    parametrization: str
    model_name: str = 'tanh_kB_L'
    error_map: ErrorMap = field(default=None, repr=False, compare=False)   # enables the warnings

    @classmethod
    def default(cls):
        """Template with the coefficients and error map distributed with the package."""
        error_map = ErrorMap.load() if ERROR_MAP_PATH.exists() else None
        return cls(**json.loads(COEFFICIENTS_PATH.read_text()), error_map=error_map)

    @property
    def coefficients(self):
        return {name: getattr(self, name) for name in COEFFICIENT_FIELDS}

    def export(self):
        """Make this template the one returned by `default` (rewrites the versioned coefficients and error map)."""
        if self.error_map is None:
            raise ValueError("The template has no error map: export it with hiclass_tools' GlobalFit.export")
        COEFFICIENTS_PATH.write_text(json.dumps(self.coefficients, indent=2) + '\n')
        self.error_map.save()

    def params(self, cb, background):
        """Template parameters (A, L, s) at cb for a background."""
        return {'A': self.A['m'][0] * cb + self.A['y0'][0],
                'L': self.L['l1'][0] * (1 + background.w0) + self.L['l2'][0] * background.wa,
                's': self.s['m'][0] * cb + self.s['y0'][0]}

    def __call__(self, k, ck, cb, w0, wa, max_error=None):
        """Predicted P_MG/P_GR - 1 at k [h/Mpc] for (ck, cb) on (w0, wa), with the base cosmology of the fit.

        With an error map, warns (TemplateWarning) when the model is outside the fitted range or next to models that
        hi_class finds unstable and, if `max_error` is given (relative, e.g. 0.2), when the estimated error is above it.
        """
        if self.error_map is not None:
            self._check(ck, cb, w0, wa, max_error)
        return self.evaluate(k, ck, cb, Background.from_theta_s(w0, wa))

    def _check(self, ck, cb, w0, wa, max_error):
        model = f"ck={ck:g}, cb={cb:g}, w0={w0:g}, wa={wa:g}"
        outside = self.error_map.outside(ck, cb, w0, wa)
        error = self.error_map(ck, cb, w0, wa)
        if outside:
            ranges = ', '.join(f"{name} in [{lo:g}, {hi:g}]" for name, (lo, hi) in self.error_map.ranges.items()
                               if name in outside)
            message = f"{model} is outside the fitted range ({ranges}): the template is extrapolated"
        elif np.isnan(error):
            message = f"{model} is next to models that hi_class finds unstable: the template may not apply"
        elif max_error is not None and error > max_error:
            message = f"{model}: estimated template error {100 * error:.0f} % is above {100 * max_error:.0f} %"
        else:
            return
        warnings.warn(message, TemplateWarning, stacklevel=3)

    def evaluate(self, k, ck, cb, background):
        """Predicted P_MG/P_GR - 1 at k [h/Mpc] for (ck, cb) on a given background."""
        params = self.params(cb, background)
        if params['s'] <= 0:
            raise ValueError(f"s must be positive, but s={params['s']:.4g} for cb={cb}")
        kB = Horndeski(ck, cb, background, self.parametrization).kB()
        return tanh_kB_L(np.asarray(k), kB, None, **params)

    def estimated_error(self, ck, cb, w0, wa):
        """Mean relative error of the template against hi_class expected at this model (for k >= k_min of the
        error map). NaN outside the fitted range or next to models that hi_class finds unstable."""
        if self.error_map is None:
            raise ValueError("The template has no error map: use GlobalTemplate.default() after a fit has been "
                             "published with hiclass_tools' GlobalFit.export")
        return self.error_map(ck, cb, w0, wa)
