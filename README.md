# Computing empirical normal modes

This repository is designed to facilitate the computation of empirical normal modes (ENMs) from atmospheric data.
## Default pipeline and legacy (IDL) options

The background-state input (mass and circulation integrals within PV contours on isentropic
levels, passed to `atmosphere_bgs`) is computed in two steps:

```python
from enm.interpolation import apply_isentropic_interpolation
from enm.integrals import get_bgs_input

ds_der = apply_isentropic_interpolation(ds_int, ds_surf, exp_type='ERA5')
ds_integrals = get_bgs_input(ds_der)
```

1. **Isentropic variables** (`method='sorted'`, `polar_modification=False`): the air in each column
   is sorted by potential temperature. The density of a level is the mass of the air in its theta
   bin, and the wind is that air's mass-weighted mean. Vorticity is the discrete curl of these
   winds, and PV is `zeta / (lait2pv * r)`.
2. **Integrals with a PV cut**: on each level and for each pole, 40 PV bins of equal mass lie between PV 0
   and a cut `q_c(theta)`, where
   `log q_c = (1 - w) log(1 PVU) + w log q_area` and `w = 3f^2 - 2f^3`. Here `q_area` is the PV
   whose contour encloses the polar cap poleward of 80.1 degrees (smoothed in theta), and `f` is the
   fraction of the hemisphere where the isentrope is above the ground. The air beyond `q_c` keeps
   its mass and is given the circulation of uniform PV `q_c`; the excess circulation goes to the first bin. Mass
   and circulation are conserved on every level.

The code that reproduces the IDL (`backwa_pvinv_nbs.pro`) is in `enm.legacy`:

| function | what it does |
| --- | --- |
| `apply_isentropic_interpolation_idl` | the IDL's interpolation: density from the Montgomery potential, polar lower-troposphere modification |
| `get_bgs_input_idl` | NH-only integrals matching the IDL "bs_" files (`legacy/isentropic_integrals_idl.py`) |
| `get_bgs_input_full_sphere_idl` | full-sphere integrals with fixed PV levels and the IDL's near-pole spike chop (`legacy/idl_spike_chop.py`), the "old implementation" |

The tests (`tests/`, run with `python -m pytest tests`) cover the default pipeline only (reading,
sorted/PCHIP interpolation, `get_bgs_input`), on one LC2 and one ERA (TRADV) time read from
`/storage`; they are skipped where the data are not available (directories set by the environment
variables `LC_DIR` and `TRADV_DIR`). The legacy functions are not tested.
`figures_scripts/implementation_paper/compute_mlm_2010012218_equalmass.py` computes the NH MLM state
with the default pipeline, or, with `--legacy`, with the old implementation.

The library `src/enm/_native/src/libenm_native.so` is built from source by `pip install -e .`.
