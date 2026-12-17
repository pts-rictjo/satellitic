# Terrain and obstacle diffraction in pyitu

**Implementation guide and applicability register**  
**Source baseline:** pyitu 0.12.22  
**Primary recommendations:** ITU-R P.619-6 (09/2025), P.526-16 (11/2025), P.452-18, P.834-9, P.835 and P.676.

This document describes what the implemented propagation methods do, how their inputs are prepared, how their outputs should be combined, and where the implementation deliberately stops. It is intended for technical users integrating `pyitu` with a link-analysis engine such as `satellitic`.

> **Important:** an implemented equation set is not automatically a complete Recommendation implementation. Each result carries status, provenance, validity and warnings. Do not remove those qualifiers when exporting results into a study report.

## 1. Scope and modelling philosophy

The terrain/diffraction subsystem separates five different concerns:

1. **Terrain data acquisition** — DEM/raster I/O, coordinate transformation, sampling and vertical-reference metadata.
2. **Profile quality** — sample spacing, nodata, discontinuities and endpoint coverage.
3. **Ray geometry** — apparent elevation and refracted ray height, including Earth curvature.
4. **Obstacle representation** — dominant edge, isolated rounded obstacle, multiple isolated edges/cylinders, or a finite-width screen.
5. **Diffraction calculation** — the selected ITU-R equation set and its assumptions.

The separation is intentional. A terrain profile is not itself a propagation loss, and a visibility/horizon test is not a diffraction model. Likewise, an obstruction by a building is not necessarily equivalent to a wide terrain ridge.

### 1.1 Model selection

| Physical situation | Recommended implemented entry point | Recommendation method | Important limitation |
|---|---|---|---|
| One dominant, wide terrain obstruction on an Earth-space path | `p619_terrain_diffraction_loss` | P.619-6 §2.6, eqs. (11)-(12), with P.526 knife edge | Single dominant obstruction approximation |
| General Earth-space lower-end terrain profile | `p619_slant_path_diffraction_loss` | P.526-16 §4.6 | Requires P.619 refracted ray-height samples; lower-end terrain profile only |
| One isolated smooth rounded ridge | `p526_single_rounded_obstacle_diffraction_loss` | P.526-16 §4.2 | Isolated-obstacle conditions and fitted apex radius required |
| Two similar isolated knife edges | `p526_double_isolated_edges_diffraction_loss` | P.526-16 §4.3, eqs. (39)-(40) | Both sequential edge losses must exceed approximately 15 dB |
| Cascaded isolated rounded terrain obstructions | `p526_profile_cylinder_diffraction_loss` | P.526-16 §4.4 | Profile-to-cylinder fit plus cascaded loss; low-level API also accepts fitted cylinders |
| One LoS sub-path between terminals/obstacles | `p526_subpath_diffraction_loss` | P.526-16 Attachment 2, eqs. (124)-(129) | Must be a LoS subsection between adjacent contact points |
| Thin, finite-width structure/screen | `p526_finite_width_screen_diffraction_loss` | P.526-16 §5.1 | Three-edge approximation, not UTD/full-wave/material model |
| Terrestrial profile horizon and smooth-Earth heights | `p452_horizon_geometry`, `p452_smooth_earth_profile_analysis` | P.452-18 Attachment 2 | Geometry/profile parameters only, not P.452 basic transmission loss |

Do not select a model solely by whichever function returns the largest loss. Select it from the physical representation and the available geometry.

## 2. Recommendation roles and dependencies

### 2.1 ITU-R P.619-6 — Earth-space interference propagation

P.619 is the system-level Earth-space recommendation. It covers interference between stations in space and stations on or near the Earth's surface, including propagation mechanisms such as free-space loss, gaseous attenuation, beam spreading, scintillation, diffraction/ducting, clutter and building entry. Its overall stated frequency range is 100 MHz to 100 GHz, but individual mechanisms have their own narrower applicability.

Implemented terrain-related functions:

- `p619_beam_clearance_profile`: Attachment E ray-height profile for clearance checks. It is geometry only; it does not fetch terrain or calculate diffraction.
- `p619_terrain_diffraction_loss`: P.619 §2.6 single-dominant-obstruction approximation, equations (11)-(12), with the knife-edge loss from P.526 §4.1.
- `p619_slant_path_diffraction_loss`: P.526 §4.6 slant-path diffraction, using caller-supplied P.619 Attachment-E refracted ray heights.
- `p619_ducting_enhanced_diffraction_loss`: P.619 §2.6 equation (13) adjustment, using caller-supplied horizon geometry. It is a time-statistical adjustment, not a deterministic terrain edge.

P.619 distinguishes apparent elevation from free-space elevation. The apparent angle is the actual refracted ray angle at the Earth terminal and is the appropriate input to the Attachment E ray treatment. Do not substitute a geometric free-space angle without converting it.

P.619 §2.6 points to P.526 methods for a variety of obstruction geometries. Its simplified equations (11)-(12) are useful for a ground obstruction far from the space terminal; they are not a general replacement for P.526 §4.6.

### 2.2 ITU-R P.526-16 — diffraction physics

P.526 provides method families for spherical-Earth diffraction, isolated obstacles, general terrestrial paths, Earth-space slant paths and thin screens.

Implemented methods in pyitu 0.12.22:

- §4.1 knife-edge equation (31), used by P.619 and other methods.
- §4.2 single rounded obstacle, equations (31)-(38).
- §4.3 similar-strength double isolated edges, equations (39)-(40).
- §4.4 cascaded isolated cylinders, equations (31)-(48), with profile-level Attachment-1 fitting and Attachment-2 sub-path processing, plus a low-level fitted-cylinder calculator.
- §4.6 Earth-space slant-path model, Bullington + effective plane-Earth + blend, equations (26), (31), (67), (69)-(70).
- §5.1 finite-width screen, equations (71)-(72), using the three-edge approximation.
- Attachment 2 LoS sub-path diffraction, equations (124)-(129).

Not yet implemented as complete end-to-end profile procedures:

- §4.5 complete general terrestrial Delta-Bullington method, including the spherical-Earth §3.2 contribution.
- §5.2 rectangular apertures/composite screens and §6 finitely conducting wedge.
- §3 complete spherical-Earth method.

The APIs do not claim these methods are implemented merely because related geometry helpers exist.

### 2.3 ITU-R P.452-18 — terrestrial profile geometry

The current P.452 support in pyitu includes Attachment 2 horizon geometry (equations 137-141) and smooth-Earth profile/effective-height/roughness geometry (equations 146-157).

These are geometry/profile calculations only. They are not the complete P.452 propagation procedure. The P.452 propagation procedure is stated for approximately 0.1-50 GHz; do not use it as an E-band propagation-loss model for 71-86 GHz. Its geometric helpers can still be useful as geometry diagnostics where their assumptions are appropriate.

### 2.4 ITU-R P.834-9 — refraction and effective Earth radius

P.834 provides the refractivity/effective-Earth-radius context used when a terrestrial profile is represented in an equivalent-Earth geometry. The equivalent Earth-radius factor must be scenario-appropriate; `k=4/3` is not a universal physical constant. For Earth-space paths at low apparent elevation, P.619 Attachment E ray tracing is the more appropriate geometry path than forcing the entire ray into a single terrestrial k-factor approximation.

P.526 §1 explicitly requires mean atmospheric refraction to be considered when deriving diffraction geometry. pyitu therefore keeps effective-radius/profile geometry inputs explicit rather than inventing a fixed atmospheric state.

### 2.5 ITU-R P.835, P.676 and supporting recommendations

- **P.835:** reference vertical atmospheric profiles (pressure, temperature and water vapour) used where an explicit standard atmosphere is required.
- **P.676:** gaseous absorption and refractivity-related calculations used by P.619 gaseous attenuation and the path-integration functions.
- **P.453:** refractivity data/formula context; not a replacement for a spatially and temporally resolved weather profile.
- **P.836:** water-vapour density statistics/maps; data acquisition is a separate input concern.
- **P.838:** rain specific attenuation; it is not part of terrain diffraction.
- **P.2108/P.2109:** clutter and building-entry mechanisms. These must be kept separate from bare-earth terrain diffraction and from the thin-screen model. They are not silently folded into the current terrain/diffraction outputs.
- **P.618:** Earth-space link statistics and complementary mechanisms. It is not a substitute for the P.619 interference-propagation context.

## 3. Terrain data and profile conventions

### 3.1 Canonical centreline profile

The P.452/P.526 terrain profile is a one-dimensional path-centreline sequence:

- distance from the Earth terminal or terrestrial transmitter/receiver, in km;
- terrain height above mean sea level (AMSL), in metres;
- explicit validity mask for padded/batched data;
- explicit vertical datum and units;
- optional separate clutter/cover data.

For P.452 general terrestrial profile methods, the first and last terrain samples represent ground beneath the antennas; antenna heights above ground are separate. For P.619/P.526 slant-path methods, the Earth-station origin and the ray-height profile must be geometrically consistent.

Do not mix ellipsoidal heights, orthometric heights and local engineering datums. Raster scale/offset is not a vertical datum transformation. The optional Rasterio source can reproject coordinates horizontally; it does not automatically transform vertical datums.

### 3.2 DEM sampling and quality

`RasterioTerrainSource`, `prepare_raster_terrain_profile`, `recommended_profile_sample_count` and `assess_terrain_profile_quality` support raster sampling and quality reporting.

Quality metrics include sample spacing, nodata fraction/gaps, endpoint coverage and abrupt adjacent height changes. These are diagnostics, not automatic corrections.

`resolve_terrain_profile_nodata` rejects missing values by default. Bounded linear interpolation is opt-in and records the filled samples. It must not be used to conceal large gaps, coastlines, cliffs, building edges or other discontinuities without a study-specific justification.

The centreline profile remains the canonical diffraction input. Radial station-surroundings samples from `sample_station_surroundings` are additional local-context diagnostics; they are not merged into the path profile.

### 3.3 Sampling resolution

P.526 §4.5 explicitly warns that large profile spacing can create significant errors due to Earth curvature and that flat water sections should not be represented only by distant endpoints. Sampling should be commensurate with the source DEM resolution and with the smallest obstruction that the analysis intends to resolve.

Oversampling a coarse DEM does not create terrain detail. Undersampling a fine DEM can erase narrow ridges and structures. The sampling policy and source DEM resolution should be retained in result metadata.

## 4. Implemented diffraction methods

### 4.1 P.619 dominant terrain edge

`p619_terrain_diffraction_loss(distance_km, terrain_amsl_m, ray_amsl_km, frequency_ghz)` computes the obstruction height relative to the ray, the approximate Earth-space diffraction parameter from P.619 equations (11)-(12), and the knife-edge loss from P.526 equation (31).

The station sample at zero distance is excluded as an obstruction candidate. The strongest candidate is reported with its sample index, obstruction height, distance, diffraction parameter and first Fresnel radius.

Use this method when a single dominant, wide terrain obstruction is a defensible representation. Do not use it as a multi-edge profile solution.

### 4.2 P.526 slant-path profile

`p619_slant_path_diffraction_loss(...)` implements the P.526 §4.6 construction:

1. Project the supplied terrain/ray samples into the local direct-ray frame.
2. Calculate the Earth-space Bullington diffraction parameter and loss.
3. Raise profile samples by the effective-plane-Earth Fresnel-radius term.
4. Determine the two effective-plane-Earth tangent angles and loss.
5. Blend the two losses using equations (69)-(70).

The profile must cover the near-terminal diffraction region. The caller supplies the ray heights; pyitu does not infer a refracted ray from only a terrain profile.

The negative apparent-elevation option is explicitly opt-in. The supplied ray-height profile must be validated for the actual interfering geometry. P.526 §4.6 warns that the blended method can underestimate diffraction over smooth terrain beyond line of sight; negative elevation does not remove that limitation.

### 4.3 Single rounded obstacle

`p526_single_rounded_obstacle_diffraction_loss(h, d1, d2, f, R)` implements:

- equivalent knife-edge loss `J(v)`;
- rounded-obstacle curvature correction `T(m,n)`;
- total `A = J(v) + T(m,n)`.

The radius `R` is the radius of curvature at the obstacle apex, estimated from a parabola fitted to the ridge profile over a vertical extent of order the first Fresnel radius. It is not the plan-view radius of a building or the radius of the whole hill.

The P.526 isolated-obstacle criteria matter: the surrounding terrain should clear at least 0.6 of the first Fresnel radius on both sides, the terminal/obstacle penumbra regions should not overlap, and there should be no specular reflection on both sides. If those assumptions are not defensible, use a profile method instead.

### 4.3 Double isolated edges

`p526_double_isolated_edges_diffraction_loss(...)` implements the similar-strength case in equations (39)-(40). The function derives the two successive sub-path heights from the overall direct-ray edge heights, calculates both knife-edge losses and applies the separation correction.

The Recommendation states that this correction is valid when both individual losses exceed about 15 dB. The function enforces that condition. The predominant-edge function selects the main edge using the larger height/first-Fresnel-radius ratio, evaluates the secondary edge on the main-edge sub-path, and applies the interaction correction.

### 4.4 Multiple isolated cylinders

`p526_profile_cylinder_diffraction_loss(...)` performs the P.526 stretched-string extraction, groups adjacent string points at spacings up to 250 m, fits cylinder parameters using Attachment 1, calculates the LoS sub-path losses using Attachment 2, and invokes the cascaded-cylinder calculation. The lower-level `p526_multiple_cylinder_diffraction_loss(...)` implements the cascaded-cylinder total after the cylinders have been fitted:

- rounded-cylinder diffraction losses;
- supplied sub-path losses;
- the successive-cylinder correction factor `C_N` from equations (46)-(48).

The lower-level API requires arrays of cylinder heights, apex radii, adjacent inter-vertex distances and `N+1` sub-path losses. The profile-level API exposes its grouping threshold and effective Earth radius, returns all string indices and fitted obstacle geometry, and requires underlying terminal ground heights if an Attachment-1 radius-fit sample coincides with a terminal. The fitting remains sensitive to profile resolution; inspect the returned cylinder radii and obstacle groups.

`p526_subpath_diffraction_loss(...)` implements Attachment 2 equations (124)-(129) for a single LoS subsection. Its input endpoints are the adjacent terminals/cylinder contact points. The implementation sets negative sub-path enhancements to zero rather than passing negative attenuation into the common positive-loss contract; this behaviour is explicitly recorded in warnings and should be revisited if a study needs signed field-enhancement terms.

### 5.1 Finite-width screens

`p526_finite_width_screen_diffraction_loss(...)` uses the three independent edge contributions (top, left side and right side) and returns both minimum and average estimates. The two estimates correspond to different amplitude/power combination assumptions and must remain separately visible in reporting.

This is not a full-wave, UTD, aperture, or material model. It does not calculate transmission through a wall, reflection from a roof, polarization-dependent material interaction or the full geometry of multiple composite screens. For building-entry loss, evaluate the relevant P.2109 model separately; do not add P.2109 and a screen loss unless the physical path justifies both and avoids double counting.

## 5. Stable `satellitic` result contract

The public type `TerrainDiffractionResult` extends `PropagationResult` and adds a versioned, model-independent payload. It is intended to let an analysis engine consume the result without importing internal pyitu modules or parsing recommendation-specific diagnostic keys.

### 5.1 Contract fields

| Field | Meaning |
|---|---|
| `contract_version` | Stable schema version; currently `1.0` |
| `mechanism` | Normalized mechanism identifier, e.g. `earth_space_slant_profile`, `single_dominant_terrain_edge`, `isolated_rounded_obstacle`, `finite_width_screen` |
| `frequency_ghz` | Calculation frequency; may be scalar or batched |
| `attenuation_db` | Primary non-negative path-loss result |
| `components_db` | Non-negative named loss components; do not sum again if already represented in the total |
| `geometry` | Input geometry needed to interpret/reproduce the calculation |
| `data_quality` | Optional profile/DEM quality metadata supplied by the caller |
| `applicability` | Recommendation, section/equations, scope and model assumptions |
| `provenance` | Recommendation edition and equation lineage |
| `diagnostics` | Model-specific intermediate values, not a stable interface |
| `warnings` | Explicit limitations and caller obligations |
| `status` | `ok`, `partial`, `unsupported`, `invalid` or `failed` |

The common `PropagationResult` fields remain available for backwards compatibility. `TerrainDiffractionResult.to_dict()` adds a `terrain_diffraction` object with the contract-specific fields. `components_db` contains non-negative loss contributions only; potentially subtractive interaction/spreading corrections remain in `diagnostics` and must not be interpreted as positive attenuation components.

### 5.2 Adapting existing results

For an existing pyitu `PropagationResult`, use:

```python
from pyitu import as_terrain_diffraction_result

contract = as_terrain_diffraction_result(
    propagation_result,
    mechanism="earth_space_slant_profile",
    frequency_ghz=83.5,
    geometry={"path_length_km": 1200.0, "apparent_elevation_deg": 8.0},
    data_quality={"dem_resolution_m": 30.0, "nodata_fraction": 0.0},
    applicability={"recommendation": "ITU-R P.526-16", "section": "4.6"},
)
payload = contract.to_dict()
```

The adapter does not invent missing geometry or data quality. The caller must provide only known values. The machine-readable JSON Schema is `docs/terrain-diffraction-result.schema.json`. The `diagnostics` mapping is deliberately not the contract: keys there may change as numerical implementations improve.

### 5.3 Consumer rules for satellitic

1. Treat `attenuation_db` as the result for that mechanism and path. Do not add a component sum to it again.
2. Check `status` and `warnings` before using the value in a regulatory result.
3. Check `applicability` before extrapolating frequency, elevation, geometry or terrain assumptions.
4. Keep deterministic terrain loss separate from time-statistical ducting/scintillation distributions.
5. Do not add P.619 dominant-edge loss and P.526 §4.6 slant-profile loss for the same obstruction; they are alternative representations unless the study explicitly models distinct mechanisms.
6. Keep clutter, building entry, diffraction, atmospheric gas, rain and free-space loss as separate named mechanisms until the link-budget layer composes them.
7. Convert dB losses to linear power only at the aggregation/link-budget layer where physically appropriate.
8. Preserve `contract_version`; reject unknown major versions rather than guessing field semantics.

## 6. Composition and avoiding double counting

A simplified clear-air Earth-space loss budget can be represented as:

`L_basic = L_free_space + A_gas + A_beam_spreading + A_depolarization + A_scintillation + A_diffraction + A_clutter + A_building_entry + ...`

This is a conceptual decomposition, not a universal instruction to add every term. Some mechanisms are conditional, statistical, correlated or defined relative to another reference. In particular:

- P.619's equation (14) composer has specific signed/statistical semantics; use it rather than ad hoc addition when that composition is the intended model.
- P.619 diffraction/ducting statistics are not a per-frame deterministic terrain value.
- A single physical obstruction should not be represented simultaneously by a dominant-edge model, a complete slant-profile model and a screen model unless those represent distinct obstacles or distinct path interactions.
- P.2108 clutter, P.2109 building entry and P.526 diffraction can overlap physically. Decide whether the DEM/profile already includes buildings/vegetation and document the chosen separation.
- Rain attenuation (P.838/P.618) is not terrain diffraction.

## 7. Frequency and standards applicability

| Recommendation/method | Frequency note | pyitu status in this subsystem |
|---|---|---|
| P.619 overall | 0.1-100 GHz overall; individual mechanisms narrower | Selected mechanisms, partial overall coverage |
| P.619 Attachment E | Ray-clearance geometry, frequency independent | Implemented selected equations |
| P.619 §2.6 / eqs. 11-12 | Earth-space dominant terrain edge | Implemented approximation |
| P.526 §4.2/§4.3/§4.4/§4.6 | Apply the selected method's geometry assumptions; do not infer every method is valid merely because P.619's overall band reaches 100 GHz | Selected equations implemented, partial coverage |
| P.526 §5.1 | Thin-screen approximation | Implemented three-edge approximation |
| P.452 propagation | Approximately 0.1-50 GHz | Not implemented as complete propagation model; geometry only |
| P.452 smooth-earth/horizon geometry | Geometry only | Selected equations implemented |

For E-band satellite-to-Earth studies, P.619 is the relevant system-level recommendation context and P.526 is the diffraction-method source. P.452 must not be used as an E-band propagation-loss model. The P.526 method's own assumptions still need to be checked; P.619's overall frequency range does not make every P.526 approximation universally accurate at every frequency.

## 8. Validation and evidence levels

The test suite distinguishes three levels:

1. **Equation regression:** independent scalar calculations in tests evaluate the published equations separately from the vectorized production functions.
2. **Recommendation anchor:** selected values/geometry from published figures or tables are checked, such as P.619-6 Figure 10 ray/obstruction geometry and P.526-16 Figure 9 knife-edge reference values.
3. **Independent implementation validation:** comparison with a separate, independently maintained implementation or formal ITU test vector.

The current release contains the first two levels for the newly added obstacle methods, including independent scalar checks of the Attachment-1 single-ridge cylinder fit. It does not claim that every P.526 method has been independently validated against a second full implementation. The P.526 §4.4 profile-to-cylinder workflow has equation-level scalar checks but still needs validation against representative real DEM profiles and a separate independent implementation. The P.526 §4.5 general terrestrial method remains future work.

For a formal study, preserve a validation record containing recommendation edition, equation numbers, test input, expected output/source, tolerance, computed output, software version and date. Do not label an internally derived scalar reference as an independent external validation.

## 9. Public API summary

```python
# Terrain preparation
RasterioTerrainSource
prepare_raster_terrain_profile
assess_terrain_profile_quality
resolve_terrain_profile_nodata
sample_station_surroundings

# P.619 Earth-space geometry and terrain
p619_beam_clearance_profile
p619_terrain_diffraction_loss
p619_slant_path_diffraction_loss
p619_ducting_enhanced_diffraction_loss

# P.526 obstacle diffraction
p526_single_rounded_obstacle_diffraction_loss
p526_double_isolated_edges_diffraction_loss
p526_double_isolated_edges_predominant_diffraction_loss
p526_multiple_cylinder_diffraction_loss
p526_profile_cylinder_diffraction_loss
p526_subpath_diffraction_loss
p526_finite_width_screen_diffraction_loss

# P.452 profile geometry
p452_horizon_geometry
p452_smooth_earth_profile_analysis

# Stable application contract
TerrainDiffractionResult
as_terrain_diffraction_result
```

## 10. Official references

Use the latest edition in force for formal work. The release was checked against these official ITU publications:

- ITU-R P.619-6 (09/2025), *Propagation data required for the evaluation of interference between stations in space and those on the surface of the Earth*: https://www.itu.int/rec/R-REC-P.619-6-202509-I/en
- ITU-R P.526-16 (11/2025), *Propagation by diffraction*: https://www.itu.int/rec/R-REC-P.526-16-202511-I/en
- ITU-R P.452, *Prediction procedure for the evaluation of interference between stations on the surface of the Earth at frequencies above about 100 MHz*: https://www.itu.int/rec/R-REC-P.452/en
- ITU-R P.834, *Effects of tropospheric refraction on radiowave propagation*: https://www.itu.int/rec/R-REC-P.834/en
- ITU-R P.835, *Reference standard atmospheres*: https://www.itu.int/rec/R-REC-P.835/en
- ITU-R P.676, *Attenuation by atmospheric gases and related effects*: https://www.itu.int/rec/R-REC-P.676/en

The recommendation documents are normative. This guide is explanatory implementation documentation and does not replace them.
