# Fitting_hi_class

The linear matter power-spectrum deviation $P_{MG}(k)/P_{GR}(k) - 1$ of Horndeski models, without running
[hi_class](https://github.com/miguelzuma/hi_class_public). You choose the modified-gravity model $(c_K, c_B)$ and
the $w_0w_a$ background, and an analytic template with six coefficients, fitted once to hi_class, gives the
deviation in milliseconds, with a warning when it is not reliable.

The repository holds two packages:

- **`horndeski_template`** (in `template/`): evaluates the template. Needs only NumPy and SciPy.
- **`hiclass_tools`**: computes the spectra with hi_class and fits the template. Only needed to change or refit it.

Units everywhere: `k`, `kB`, `kJ` in **h/Mpc**, `P(k)` in **(Mpc/h)³**.

## Quick start

```bash
pip install "git+https://github.com/JoseCDS17/Fitting_hi_class.git#subdirectory=template"
```

```python
import numpy as np
from horndeski_template import GlobalTemplate

template = GlobalTemplate.default()

k = np.logspace(-3, 1, 200)                                     # h/Mpc
deviation = template(k, ck=1e4, cb=1.0, w0=-0.82, wa=-0.65)     # P_MG/P_GR - 1
```

To get $P_{MG}$, multiply your GR spectrum of the same background by `1 + deviation`. The rest of the cosmology is
fixed (see [Model](#model)), and the coefficients come with the package.

[`template/examples/template_examples.ipynb`](template/examples/template_examples.ipynb) has worked examples: one
model on ΛCDM, a sweep over $(c_K, c_B)$, and a path from ΛCDM to the DESI DR2 background.

### Warnings and estimated error

Calling the template warns (`TemplateWarning`) when the model is outside the fitted range or next to models that
hi_class finds unstable. If you pass `max_error`, it also warns when the estimated error of the template is above it:

```python
deviation = template(k, ck=1e4, cb=1.0, w0=-0.82, wa=-0.65, max_error=0.2)   # also warns if the error is above 20 %
template.estimated_error(ck=1e4, cb=1.0, w0=-0.82, wa=-0.65)               # mean relative error against hi_class
```

The estimated error interpolates linearly in $(w_0, w_a, \log_{10} c_K, c_B)$ the error of the template against
every spectrum of the fit grid, so it is measured on the same data used to fit the coefficients.

## Model

Every hi_class run has $\alpha_M = \alpha_T = 0$ and $M_*^2 = 1$, leaving two free functions that follow the dark
energy (`propto_omega`):

$$\alpha_K = c_K \, \Omega_{DE}(a), \qquad \alpha_B = c_B \, \Omega_{DE}(a)$$

The background is $w_0w_a$, and $P_{GR}$ is a GR run with a $w_0w_a$ fluid of the same $(w_0, w_a)$, so the
deviation isolates the modified perturbations. The rest of the cosmology is fixed to Planck 2018 (TT,TE,EE+lowE+lensing):
$100 \, \theta_s = 1.04030$ (the value CLASS gives for $h = 0.6736$), $\omega_b = 0.02237$, $\omega_{cdm} = 0.1200$, $A_s = 2.100\times10^{-9}$,
$n_s = 0.9649$, with massless neutrinos ($N_{\rm eff} = 3.046$; a mass of $0.06$ eV changes $y(k)$ by less than 1\%). With $\theta_s$ fixed, $h$ and $\Omega_{m,0}$ change with the background; the template
derives them analytically from $\theta_s$.

## The template

The deviation at $z=0$ is a step in $\log_{10} k$ located at the braiding scale:

$$\frac{P_{MG}}{P_{GR}} - 1 = L + A\left(\tanh\left[2\log_{10}\frac{s \, k}{k_B}\right] + 1\right)$$

- $L$ is the deviation at large scales ($k \ll k_B$). It depends only on the background and vanishes in ΛCDM.
- $2A$ is the height of the step and $k_B/s$ its position. Both depend on $c_B$.
- $c_K$ enters only through $k_B$.

Six coefficients cover every background:

$$A = m_A \, c_B + y_{0,A}, \qquad s = m_s \, c_B + y_{0,s}, \qquad L = \ell_1 (1 + w_0) + \ell_2 \, w_a$$

| Coefficient | $m_A$ | $y_{0,A}$ | $m_s$ | $y_{0,s}$ | $\ell_1$ | $\ell_2$ |
|---|---|---|---|---|---|---|
| Value | 0.02419 | 0.00160 | −0.36615 | 1.27141 | 0.03725 | 0.01823 |
| Error | 0.00004 | 0.00004 | 0.00152 | 0.00191 | 0.00106 | 0.00029 |

The braiding scale is computed analytically, with $D = \alpha_K + \tfrac{3}{2}\alpha_B^2$:

$$k_B = \sqrt{\frac{D}{\alpha_B^2} \, \Omega_{DE} \, (1 - w_{DE}) + \frac{9}{2} \, \Omega_m}\;\frac{aH}{c}$$

For $c_K \gg 1$ it grows as $\sqrt{c_K}$, so $k_B/\sqrt{c_K}$ depends only on $c_B$ and on the background.

### Range of validity

The template has only been tested inside the fitted ranges, and the template warns outside them:

| Quantity | Range |
|---|---|
| $w_0$ | $[-1, -0.6]$ |
| $w_a$ | $[-1.5, 0]$ |
| $c_K$ | $[10^3, 10^6]$ |
| $c_B$ | $[0.5, 1.5]$ |
| $k$ | $[3\times10^{-3}, 10]$ h/Mpc |
| Redshift | $z = 0$ only |
| Spectrum | linear $P(k)$ |

2230 of the 65100 requested models were rejected by hi_class for a gradient instability. All of them have
$c_B \leq 0.61$ (2020 at $c_B = 0.5$, 210 at $c_B = 0.61$).

### Accuracy

Measured on the `fit_DE_grid_wide` data used for the fit (651 backgrounds, 62870 spectra), for
$k \geq 3\times10^{-3}$ h/Mpc. The relative error is $\langle|y - y_{\rm fit}|\rangle / \langle|y|\rangle$ for each
spectrum, so it is a fraction of the deviation, not of $P(k)$.

| Mean relative error per background | Median | Maximum |
|---|---|---|
| One free fit per spectrum (3 parameters each) | 4.13 % | 5.52 % |
| Global template (6 coefficients) | 14.32 % | 42.09 % |

- 516 of the 651 backgrounds have a template error below 20 %. The worst are the corners
  $(w_0, w_a) = (-1, -1.5)$ and $(-0.6, 0)$.
- The error depends mostly on $c_B$: it is largest at $c_B = 0.5$ and smallest around $c_B \approx 1.4$.
- In units of $P_{GR}$, the $|{\rm template} - {\rm hi\_class}|$ of a spectrum has a median of 0.32 % averaged
  over $k$ and 0.65 % at its worst $k$. The largest value over all spectra is 4.7 %. For scale, the median
  peak deviation is 4.4 %.
- $L(w_0, w_a)$ is the weakest ingredient: its fit has $R^2 = 0.827$.

## Working with the code

This part is for changing the model, the ranges or the fit. It needs hi_class, which runs the spectra.

### Installation

Requires Python ≥ 3.10, a C compiler, and LaTeX for the figures (`use_style()` enables `text.usetex`; on
Debian/Ubuntu, `sudo apt install texlive-latex-extra cm-super dvipng`).

```bash
git clone --recurse-submodules https://github.com/JoseCDS17/Fitting_hi_class.git
cd Fitting_hi_class

python3 -m venv hiclass_env
source hiclass_env/bin/activate
pip install "numpy<2" scipy matplotlib lmfit "cython<3" setuptools jupyter

# Compile hi_class and install its Python wrapper (classy) in the environment
cd hi_class_public
make clean && make -j
cd ..

# Install both packages (editable)
pip install -e ./template -e .
```

The working environment uses Python 3.11, NumPy 1.26.4, Cython 0.29.36 and lmfit 1.3.4. See the hi_class/CLASS
README for compilation issues.

### Compute spectra

Edit the configuration block of `scripts/compute_spectra.py` and run it from the project root:

```bash
python scripts/compute_spectra.py
```

| Option | Meaning |
|---|---|
| `NAME` | Name of the dataset in `data/spectra/` |
| `PARAMETRIZATION` | `'propto_omega'` ($\alpha_X = c_X \, \Omega_{DE}$) or `'dust'` ($\alpha_X = c_X \, a^3$) |
| `BACKGROUNDS` | List of $(w_0, w_a)$ |
| `k`, `cK`, `cB` | Wavenumbers [h/Mpc] and the $(c_K, c_B)$ grid |
| `WORKERS` | Parallel processes |

The result goes to `data/spectra/<NAME>.pkl`, or to one file per background in `data/spectra/<NAME>/` when several
backgrounds are given. Backgrounds already saved are skipped, so an interrupted grid resumes by relaunching the
script. Each file stores every parameter used. The base cosmology is `BASE_COSMO` in `hiclass_tools/config.py`.

### Analyse and fit

```python
from hiclass_tools import load_spectra, load_spectra_group, fit_template, fit_global_template

# One background
spectra = load_spectra('fit_LCDM')
deviation = spectra.deviation(ck=1e3, cb=0.5)       # P_MG/P_GR - 1
kB, kJ = spectra.scales(ck=1e3, cb=0.5)
tfit = fit_template(spectra, 'tanh_kB')

# Grid of backgrounds: {(w0, wa): SpectraSet}
sets = load_spectra_group('fit_DE_grid_wide')
gfit = fit_global_template(sets, k_min=3e-3)
```

There are two pipelines:

- **Per background**, `fit_template(spectra, model)`: fits each $(c_K, c_B)$ spectrum with a model, fits each of
  its three parameters linearly in $c_B$ for every $c_K$, $p = m(c_K) \, c_B + y_0(c_K)$, and averages $m$ and
  $y_0$ over $c_K$.
- **Global**, `fit_global_template(sets)`: fits every spectrum of every background with `tanh_kB_L`, fits $A$ and
  $s$ linearly in $c_B$ with all the spectra at once (weighted by their errors), and fits the mean $L$ of each
  background as $L = \ell_1(1 + w_0) + \ell_2 w_a$.

Both accept `k_min` and `k_max` to restrict the fitted range, and `method` for the lmfit minimiser. The models
available are:

| Model | Form |
|---|---|
| `tanh_kBkJ` | $a \tanh\left[s \, \frac{\log_{10}(k/\sqrt{k_B k_J})}{\log_{10}(k_B/k_J)}\right] + b$ (needs $k_B > k_J$) |
| `tanh_kB` | $a \tanh\left[2\log_{10}(s \, k/k_B)\right] + b$ |
| `tanh_kB_L` | $L + A\left(\tanh\left[2\log_{10}(s \, k/k_B)\right] + 1\right)$ |

To add a model, write its function and add a `TemplateModel` entry to `MODELS` in `hiclass_tools/fitting.py`.

Templates are saved locally with `save(name)` (`data/templates/<name>.pkl`) and loaded with `load(name)`. To
publish a global fit, so that `GlobalTemplate.default()` returns it, call `gfit.export()` and commit
`template/horndeski_template/coefficients.json` and `error_map.npz`.

### Notebooks and datasets

| Notebook | Content | Dataset |
|---|---|---|
| `fitting/fit_LCDM`, `fitting/fit_w0wa` | The three per-background fitting steps on one background | `fit_LCDM`, `fit_w0wa` |
| `fitting/fit_DE_grid` | Per-background fits as maps over $(w_0, w_a)$ | `fit_DE_grid` |
| `fitting/fit_global` | The global template, its error maps and the region where it works | `fit_DE_grid_wide` |
| `range_application/range_{LCDM,w0wa}_{ckhigh,cklow}` | Deviations with $k_B$ and $k_J$ for large and small $c_K$ | same names |
| `range_application/range_DE_grid` | Deviations across a 5×5 grid of backgrounds | `range_DE_grid_wide` |
| `range_application/scales_w0wa` | Maps of $k_B$, $k_J$ and $c_s^2$ over $(w_0, w_a)$ | computed in the notebook |

| Dataset | Backgrounds $(w_0, w_a)$ | $c_K$ | $c_B$ | $k$ [h/Mpc] |
|---|---|---|---|---|
| `fit_LCDM` | $(-1, 0)$ | 10 in $[10^3, 10^6]$ | 10 in $[0.5, 1.5]$ | 100 in $[10^{-3}, 10]$ |
| `fit_w0wa` | $(-0.82, -0.65)$ | 10 in $[10^3, 10^6]$ | 10 in $[0.5, 1.5]$ | 100 in $[10^{-3}, 10]$ |
| `fit_DE_grid` | 10×10, $w_0 \in [-1, -0.7]$, $w_a \in [-1, 0]$ | 10 in $[10^3, 10^6]$ | 10 in $[0.5, 1.5]$ | 50 in $[10^{-3}, 10]$ |
| `fit_DE_grid_wide` | 21×31, $w_0 \in [-1, -0.6]$, $w_a \in [-1.5, 0]$ | 10 in $[10^3, 10^6]$ | 10 in $[0.5, 1.5]$ | 50 in $[10^{-3}, 10]$ |
| `range_DE_grid_wide` | 5×5, $w_0 \in [-1, -0.6]$, $w_a \in [-1.5, 0]$ | 10 in $[10^3, 10^6]$ | 9 in $[0.61, 1.5]$ | 50 in $[10^{-3}, 10]$ |
| `range_LCDM_ckhigh`, `range_w0wa_ckhigh` | $(-1, 0)$, $(-0.82, -0.65)$ | 6 in $[10^2, 10^7]$ | 5 in $[0.5, 1.5]$ | 100 in $[3\times10^{-4}, 10]$ |
| `range_LCDM_cklow`, `range_w0wa_cklow` | $(-1, 0)$, $(-0.82, -0.65)$ | 6 in $[0.1, 20]$ | 5 in $[0.5, 1.5]$ | 100 in $[3\times10^{-5}, 10^{-2}]$ |

Figures are written out in the notebooks. `hiclass_tools/plotting.py` only provides the style and colour scales.

### Structure

```
template/                 horndeski_template: evaluate the template without hi_class (NumPy, SciPy)
  pyproject.toml
  horndeski_template/
    coefficients.json the coefficients of the published fit
    error_map.npz     error of the published fit on its grid, used by the warnings
    constants.py      constants, base physical densities, from_theta_s calibration
    background.py     Background(w0, wa, Omega_m0): H, Omega_m, Omega_DE, w_eff...
    horndeski.py      Horndeski(ck, cb, background, parametrization): alphas, cs2, kJ, kB
    template.py       GlobalTemplate: the analytic template, with warnings
  examples/
    template_examples.ipynb   how to use the template
hiclass_tools/            computes the spectra with hi_class and fits the template (uses horndeski_template)
  config.py         data path, base cosmology for every CLASS run
  background.py     Omega_m0 from CLASS
  spectra.py        SpectraSet: runs hi_class (GR + MG grid in parallel), save/load
  fitting.py        template models, fitting pipelines, Template and GlobalTemplate with save/load/export
  plotting.py       matplotlib style and colour scales
scripts/
  compute_spectra.py
notebooks/
  fitting/             fit_LCDM, fit_w0wa, fit_DE_grid, fit_global
  range_application/   range_{LCDM,w0wa}_{ckhigh,cklow}, range_DE_grid, scales_w0wa
hi_class_public/       hi_class (git submodule)
data/                  generated locally, not versioned
  spectra/   computed spectra
  templates/ saved templates
```

## hi_class

All the power spectra are computed with **hi_class**, the Horndeski extension of the Boltzmann code CLASS, taken
from [miguelzuma/hi_class_public](https://github.com/miguelzuma/hi_class_public) (branch `hi_class`). It is included
as a git submodule in `hi_class_public/`, pinned to the exact commit used (tag `v3.0`), and is not modified. Please
cite the hi_class and CLASS papers listed in its README when using this code.
