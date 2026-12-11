# LC outputs computed before the longitude fix

## The problem
The LC TRADV files hold one 60° wavelength of the wavenumber-6 life cycle, but before 2026-12-11 they were read with
`enm.io.legacy_tradv.read_tradv`, which labels the 180 longitudes 0–358°. As a result:
- **Vorticity:** the ∂v/∂λ term of the isentropic vorticity was 6 times too small. That changed the PV labels and the
  circulation inside the PV contours (largest change in contour circulation: ~0.02% on day 0, ~0.3% on day 3,
  1.4–2.6% on day 5).
- **Area weights and zonal means:** unaffected.

The fix: the LC scripts now use `enm.io.read_lc_tradv`, which returns the true 0–60° longitudes (see
`src/enm/io/igcm_lifecycles.py`). The vorticity uses the coordinate spacing and wraps round the sector.

## Recomputed with the fix
- `output_sfc/` (2 K) and `output_sfc_dth1/` (1 K): LC1 and LC2, days 0–5.
- The previous versions are kept in `output_sfc_pre_lonfix/` and `output_sfc_dth1_pre_lonfix/`.

## Not recomputed: still pre-fix
- `output/`, `output_bottomfull_idl/`, `output_bottomfull_mass/`
- `output_sfc_adjsave/`, `output_sfc_adjw/`, `output_sfc_noadj/`, `output_sfc_smadj/`
- `output_sfc_nointerp/`, `output_sfc_nointerp_top/`
- `output_sfc_modelpv/`, `output_sfc_modelpvlabel/`
- `output_sfc_dth2_th0245/`, `output_sfc_dth4/`
- `q_capped/`, `q_capped_sfc/`
- `idl_chop/`, `idl_chop_sfc/`, `idl_integrals/`, `idl_integrals_python/`

Figures made from these folders are pre-fix too. Rerun the corresponding `compute_mlm_lc_equalmass.py` options to update
them.
