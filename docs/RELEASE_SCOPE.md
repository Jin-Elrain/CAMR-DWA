# Selected-setting release: scope and scientific transparency (draft)

This curated release contains the frozen final runtime and the 2,240 selected-setting
confirmation episodes used for the paper, the archived prediction/density results,
and the independent 150-scene official nuScenes validation results. It is a derived
subset of the original public Version 1 archive, not a new experiment; no selected-setting
episode value or reported table value has been changed. The earlier public record
remains available at [Mendeley Data Version 1](https://doi.org/10.17632/v92vcgvfr4.1).

## Parameter selection and limits of the comparison

The four navigation methods shared each candidate's parameters on the synthetic
development population. Candidate ranking prioritized multimodal success rate,
then multimodal target collision rate, completion time with failures penalized,
risk exposure, and candidate identifier. The selected setting was frozen before
evaluation on separate environment seeds from the same artificial scenario generator.
The reported comparison is conditional on that selected configuration; shared
parameters do not establish method-neutral tuning.

On the same confirmation population, the earlier predictive setting yielded Top-1
success 93.57% and multimodal success 91.31%, whereas the selected common setting
yielded 94.76% and 99.05%, respectively. This sensitivity comparison is important
for interpreting the navigation conclusions. Exhaustive development search grids,
per-candidate outputs and the other 2,240 historical/comparator episode records
are not included in the curated distribution; original Version 1 and the author
archive preserve them. The exact original replay on all 4,480 episodes should
be evaluated using the original record rather than treating this curated subset
as a replacement for its immutable original provenance.

For prediction, the original internal validation was used for model selection.
The final formal runs for the selected architectures and seeds are retained;
the independent 150-scene official-validation result archive is unchanged.
No original weights, raw nuScenes data or processed sample-level trajectories
are distributed.

## Reproduction scope

The new checksum manifest and selected navigation manifest describe the derived
subset, not the original full archive. The archived Table 4 and Table 5 full
replay metrics and Table 6 selected-setting episode records can be verified
without original weights or nuScenes. Figures 3 and 4 use the preserved selected
episode inputs; the two accompanying configuration files are explicitly derived
from the final paper configuration. They do not substitute for original
completion receipts. Re-generating Figure 2 or exact inference with the
original model requires authorized private data and model checkpoints.
The original model provenance check additionally requires the original
development-search source file from the authorized original snapshot; its
SHA-256 check has not been waived. This source is not required for new
training/inference using the selected paper configurations.

No guarantee of real-world collision-free behavior or fresh end-to-end
reproduction is implied.
