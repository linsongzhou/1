# Current JRC Algorithm Review

This review is based on `point_cloud_processing_engine.py` as parsed before the JRC upgrade. It documents the current JRC, Z2 and Grasselli behavior so the upgrade can preserve compatibility while correcting the main numerical problems.

## Reviewed Code Locations

- `profile_indices(shape, angle_deg, count=9)`: lines 292-310
- `jrc_from_profile(profile, spacing)`: lines 313-321
- `jrc_from_barton_z2_length(z2, length)`: lines 324-330
- `calculate_roughness_metrics(points)`: lines 1031-1074
- `coordinate_profile_from_points(...)`: lines 1238-1263
- `calculate_grasselli_analysis(...)`: lines 1317-1409
- `calculate_jrc_page()`: lines 2600-2639
- `export_jrc_page_report()`: lines 2641-2678
- `calculate_grasselli_page()`: lines 3071-3098
- `export_grasselli_page()`: lines 3175-3203
- `load_current_jrc_to_mechanics()`: lines 3731-3743
- `current_z2_for_mechanics()`: lines 3745-3769
- `calculate_joint_mechanics(...)`: lines 1412-1474

## Existing JRC and Z2 Formulae

### `jrc_from_profile`

For a profile `z_i` and a scalar spacing `spacing`, the current code computes:

```text
Z2 = sqrt(mean(((z[i+1] - z[i]) / spacing)^2))
JRC = 51.85 * Z2^0.6 - 10.37
```

Inputs:

- A one-dimensional height array.
- One scalar spacing value.

Outputs:

- `(Z2, JRC)`.

Scale handling:

- The formula has no explicit profile length term.
- It is strongly sensitive to the supplied spacing because Z2 is a slope RMS.
- The existing caller often supplies `sqrt(dx * dy)` rather than the actual distance along each sampled profile.

Risk:

- For diagonal profiles, the physical distance between samples is not `sqrt(dx * dy)`.
- Rounding pixel indices can create duplicated points; duplicated physical samples reduce `dz` artificially or create repeated height samples, biasing Z2 and JRC.

### `jrc_from_barton_z2_length`

The current function computes:

```text
ratio = abs(Z2) / L
JRC = 32.2 + 32.47 * log10(ratio)
```

Inputs:

- `z2`
- `length`

Outputs:

- A scalar JRC.

Scale handling:

- It contains a length term, but divides a dimensionless Z2 by length. That creates a dimensional inconsistency unless the original empirical definition used a different Z2-like quantity.
- This function is currently used in the mechanics helper path to convert a Z2 value to an initial JRC.

Risk:

- The source and unit convention are not documented.
- The value can change simply by changing length unit, so it is retained only as a legacy reproducibility model.

### Classic log Z2 relation

The requested upgrade adds the commonly cited engineering form:

```text
JRC = 32.2 + 32.47 * log10(Z2)
```

This is not the current default in the code before the upgrade. It should be exposed as a named model rather than silently replacing legacy behavior.

## Existing Direction Handling

`calculate_roughness_metrics` currently loops over:

```python
for angle in (0, 45, 90, 135):
```

The current "JRC综合" is:

```text
mean(all profile JRC values from the four fixed directions)
```

Problems:

- Only four directions are evaluated.
- Forward and reverse shear are not separated.
- Directional JRC statistics are averaged together, losing anisotropy.
- No confidence interval or quality indicator is reported.

## Existing Profile Extraction

`profile_indices` samples a line in pixel coordinate space:

```python
rr = round(y)
cc = round(x)
```

Then heights are read using `z[rr, cc]`.

Problems:

- Rounding can sample the same pixel more than once, especially for shallow or steep angles.
- The returned profile has no physical distance array.
- Offsets are generated from `min(rows, cols)`, not physical width.
- The current `count` parameter is passed only by default in the roughness function. The JRC page's `self.jrc_profile_count` is parsed for profile display coordinates, but it is not used in the four-direction `calculate_roughness_metrics` computation.
- Diagonal physical spacing is not calculated from actual XY coordinates.

## Existing Axis Profiles

`coordinate_profile_from_points` reconstructs a new square grid, re-levels the grid with `plane_level`, then extracts one U or V axis-aligned profile.

Problems:

- It performs a new interpolation and plane fitting independent of the main JRC calculation.
- It is limited to U/V profiles and does not represent arbitrary shear direction.
- Its spacing is correct for axis-aligned U/V profiles only.

## Existing Grasselli Algorithm

`calculate_grasselli_analysis` currently:

1. Applies `statistical_denoise(points)` internally.
2. Builds a new square grid with `grid_surface`.
3. Re-fits and removes a plane with `plane_level`.
4. Computes:

```text
dip = atan(sqrt((dz/dx)^2 + (dz/dy)^2))
```

5. Builds an omnidirectional cumulative slope curve.
6. Fits:

```text
A_theta = L0 * ((theta_max - theta) / theta_max)^C
```

This is an omnidirectional slope magnitude fit, not a shear-direction Grasselli calculation. It does not identify facing facets for a given shear direction.

Problems:

- It does not use a shear direction.
- It uses total slope magnitude, so forward and reverse shear are identical.
- It uses a square grid size even when physical X/Y spans differ.
- It silently falls back to artificial fit parameters on `curve_fit` failure:

```python
popt = [1.0, max(theta_max_data, theta_data.max() + bin_width), 1.0]
```

- It bounds `L0` to `[0.5, 1.5]`, which can hide physically impossible area ratios.

## Existing JRC Page Workflow

`calculate_jrc_page`:

1. Gets ROI/top-surface points.
2. Calls `calculate_roughness_metrics(points)`.
3. Separately extracts one U and one V profile using `coordinate_profile_from_points`.
4. Runs `jrc_from_profile` on those two profiles.
5. Displays "JRC综合" as the primary result.

Problems:

- The page's "剖面条数" input is not used in the default JRC综合 calculation.
- It mixes a four-direction roughness calculation with two additional U/V profiles generated from another grid.
- It does not store full directional profiles or quality information.

## Existing Export

`export_jrc_page_report` exports the flat `last_jrc_metrics` dictionary and optional U/V profile data.

Problems:

- No all-direction table is exported.
- No per-profile table is exported.
- No Grasselli directional fit table is exported.
- No local JRC map, resolution analysis, bootstrap interval, metadata, or warnings file exists.

## Existing Mechanics Coupling

`load_current_jrc_to_mechanics` reads:

```python
self.last_jrc_metrics["JRC综合"]
```

and copies it directly into the mechanics page.

Problems:

- It does not know whether the value is legacy, geometry-equivalent, or calibrated.
- It does not check quality level.
- It does not warn that a geometry-equivalent JRC is not direct-shear calibrated.

`calculate_joint_mechanics` uses the Barton-Choubey scale correction:

```text
JRCn = JRC0 * (Ln / L0)^(-0.02 * JRC0)
phi_peak = phi_b + JRCn * log10(JCS / sigma_n)
tau_peak = sigma_n * tan(phi_peak)
```

The formula itself is kept unchanged. The input provenance and quality need to be improved.

## Repeated Preprocessing and Interpolation

The following repeated steps can make JRC results inconsistent:

- `calculate_roughness_metrics` builds a grid and levels it.
- `coordinate_profile_from_points` builds another grid and levels it again.
- `calculate_grasselli_analysis` denoises, grids and levels again.
- Drawing functions can call gridding routines independently of the calculation.

The upgraded workflow should build one JRC `SurfaceGrid` from the selected processed ROI and share it between Z2, Grasselli, direction scanning, local maps and plots.

## Likely Bias Sources

Potentially high JRC:

- Too-small effective spacing for diagonal profiles.
- Noise retained in gridded profiles.
- Cubic interpolation overshoot in other paths.
- Single abnormal triangular facet controlling `theta_max`.

Potentially low JRC:

- Rounded pixel profiles repeating pixels.
- Averaging all directions, including smooth directions, into one "综合" value.
- Re-leveling and smoothing from repeated gridding.
- Convex-hull outside fill or nearest fill hiding missing regions.

## Upgrade Decisions

- Keep legacy functions for compatibility.
- Default new JRC is `geometry_equivalent_jrc`, based on directional multi-profile Z2 until direct shear calibration is supplied.
- Grasselli output is a 3D geometric index, not JRC, unless a calibration model is provided.
- Preserve raw and clipped JRC values separately.
- Use physical distances and masks throughout the new algorithm.
