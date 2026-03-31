# RSTPM_IMMUTABLE_SPEC

This document is the immutable project specification.
Its job is to preserve the canonical method and prevent architectural drift across multi-turn AI implementation.

## 1. Canonical project goal
Build a paper-faithful AIS-based real-time ship trajectory prediction system for inland waterways:
historical AIS preprocessing -> CDDTW clustering -> per-cluster RSTPM training -> online cluster matching -> recursive real-time prediction -> multifork candidate-branch reasoning.

## 2. Canonical state
S(t) = {LON, LAT, SOG, COG}

## 3. Canonical preprocessing order
1. Filter abnormal/noise data
2. Detect and remove stay / anchored segments
3. Extract voyage trajectories
4. Repair missing dynamic data using interpolation and resampling
5. Prepare normalized downstream data

## 4. Canonical CDDTW sequence
1. Start/end point clustering with optimized DBSCAN
2. Intra-cluster improved DTW refinement
3. Feature trajectory extraction
4. Feature trajectory similarity merge

## 5. Canonical improved DTW intent
Keep matching close to the diagonal and reduce one-point-to-many-point matching.
Do not silently replace with standard DTW.

## 6. Canonical RSTPM structure
Input -> LSTM -> Dropout -> Dense -> Output

## 7. Canonical training mode
Each final trajectory cluster owns its own model, scaler, and feature trajectory assets.

## 8. Canonical online flow
real-time AIS -> light aligned preprocessing -> vessel buffer update -> cluster matching -> cluster-specific model/scaler -> rolling prediction -> inverse transform -> output

## 9. Canonical multifork logic
Before reaching a fork:
- predict candidate downstream branches
- use historical prior/frequency
- use channel centerline consistency / deviation
- choose the most plausible branch
Do not collapse this into a single-path shortcut.

## 10. Canonical sinuosity logic
Use C = L / L' as a first-class feature for parameter prior selection.
As a prior trend:
higher sinuosity -> fewer steps, more hidden units.

## 11. Canonical evaluation scope
- cluster compactness / intra-cluster distance
- trajectory distance error
- speed error
- heading/course error
- GRU baseline comparison

## 12. Default engineering priors
- batch size default prior: 128
- keep parameters config-driven
- keep artifacts stage-specific and reloadable

## 13. Forbidden drifts
- single global model as default replacement
- plain DBSCAN-only replacement for CDDTW
- skipping cluster matching in online inference
- removing multifork candidate reasoning
- using invalid AIS directional codes as real values
- building windows across voyage boundaries
- random point-level train/test leakage