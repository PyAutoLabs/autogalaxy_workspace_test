The `light` folder contains configuration files for the default priors assumed for light profiles in **PyAutoGalaxy** (e.g. `Sersic`, `Gaussian`).

# Folders

- `standard`: Configs for standard light profiles (specified via `ag.lp.`), which include an `intensity` parameter to control their overall amount of emission.
- `linear`: Configs for linear light profiles (specified via `ag.lp_linear.`), where the `intensity` parameter is implicitly solved for via linear algebra.
- `operated`: Configs for operated light profiles (specified via `ag.lp_operated.`), where the light profile represents the already PSF convolved emission.
- `linear_operated`: Configs for linear operated light profiles (specified via `ag.lp_linear_operated.`), which behave like operated light profiles but with a linearly solved for `intensity`.

# Where the other profiles get their priors

A profile with no entry here uses the entry of its parent class. A linear (`ag.lp_linear.`), operated (`ag.lp_operated.`)
or linear operated (`ag.lp_linear_operated.`) profile therefore uses the priors of its standard profile in `standard`:
editing `effective_radius` of `Sersic` in `standard/sersic.yaml` also changes `ag.lp_linear.Sersic`. The `linear`, `operated`
and `linear_operated` folders only hold the entries which differ: the `ell_comps` of the linear and operated `Sersic`, and the
`sigma` of the operated and linear operated `Gaussian`.

Shapelets (specified via `ag.lp_linear.`) use the defaults of the **PyAutoGalaxy** library.

To give one of these profiles its own priors, add a file with its class name, e.g. `linear/moffat.yaml` with a `Moffat` entry.
For shapelets the file is e.g. `linear/shapelets/polar.yaml` with a `ShapeletPolar` entry.
