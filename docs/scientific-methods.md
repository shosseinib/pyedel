# Scientific methods

PyEDEL provides components for investigating whether receptor-dependent
information improves prediction beyond ligand chemistry for unseen compounds.
The unit of scientific evaluation is a defined target and experimental endpoint.
The following workflow describes how to use the components together; it does not
prescribe one universally optimal receptor ensemble or learner.

## Experimental endpoints and molecular identity

Establish target, construct, compound, assay and source-record identities before
combining measurements. Retain the source structure, stereochemical information,
units and censoring relation. Different endpoint kinds are not interchangeable.
The general `ConcentrationEndpoint` type can represent Ki, Kd and IC50, but the
operational regression-label builder accepts only uncensored Ki.

`pki_from_concentration` calculates the dimensionless quantity
`-log10(Ki / 1 M)`. For example, 100 nM corresponds to pKi = 7. The input must be
finite, positive and explicitly expressed in a supported concentration unit.

`build_operational_labels` forms one label per compound for the requested target.
It requires compatible compound identities, one measurement per observation,
a common assay identifier and concentration unit within a compound, and distinct
source records. Compatible repeated observations are averaged on the pKi scale.
The returned dispersion describes the input values; independence is not established.
A common assay identifier is a necessary software check, not proof of experimental
comparability. Curate the observations before calling the builder.

See the [data reference](api/data.rst) and [evaluation reference](api/evaluation.rst).

## Receptor states, preparation and docking

Define receptor states and their source chains separately from their prepared
files. Keep co-crystal ligand linkages, source aliases, preparation decisions and
execution provenance. Preparation can change chemical representations. Inspect
standardization review reasons, residue templates, alternate locations, terminal
chemistry and atom mappings before accepting a derivative. A valid file format
alone is not evidence of chemically correct preparation.

Use the [preparation reference](api/prep.rst) and [receptor reference](api/receptors.rst).
For each admissible receptor/compound combination, record the external executable,
version, scoring configuration, seeds, input artifacts and output artifacts.
Use the [docking reference](api/docking.rst) and
[supported environments](environments.md) for executable requirements.

A pose geometry describes coordinates; a pose rank describes the engine's ordering;
a docking score is a computational quantity in its own scoring convention.
Vina RMSD bounds are relative to its best mode, not the experimental native pose.
Do not treat a score as a measured Ki or convert it to pKi as though it were a
measured concentration. Review physical plausibility, localization and chemical
identity independently of successful execution.

## Feature representations and missingness

Keep ligand-only descriptors and fingerprints separate from receptor-dependent
measurements. Use explicit feature coordinates and schema identifiers, and preserve
compound and receptor-state keys during assembly. A receptor count, a pose count
and a number of fitted learners refer to different axes.

`project_vina_affinity` extracts the source-native rank-1 Vina affinity for the
Vina scoring configuration. Rank 1 is a selection rule, not proof of native-pose
recovery. `aggregate_seed_scores` implements a specific three-seed median feature:
all three expected observations must be available; otherwise the result records
missingness without imputation. This is a particular representation, not a
requirement that every PyEDEL workflow use three seeds.

Use `build_ligand_only_view`, `build_early_fusion_view` and
`build_receptor_expert_views` for the supported representation layouts. A
`ModelingMatrix` requires consistent ordered feature coordinates. For matched
comparisons, `build_matched_complete_case_mask` retains only compounds complete
in every declared configuration and records exclusions. Report the resulting
coverage and assess selection bias; complete-case filtering does not correct it.
See the [feature reference](api/features.rst).

## Learning and combining predictions

Early fusion places receptor-dependent measurements into a joint representation.
Receptor-local fitting instead trains separate predictors for each admissible
receptor/member pair. These are distinct ways of using structural information.
A single learner and an ensemble learner can be applied to either representation
when the corresponding input contracts are satisfied.

The [modeling reference](api/modeling.rst) includes tree-based estimators, bagging,
boosting and combinations of candidate regressors. `fit_averaging_regressor` uses
an unweighted mean. `fit_stacking_regressor` trains a meta-regressor on
out-of-fold base predictions. `fit_super_learner` learns non-negative weights
summing to one from out-of-fold predictions under squared-error loss. These
functions refit base estimators on their supplied training population.
Do not include outer assessment labels in that population or in weight learning.

See [receptor-local regression](receptor-ensemble.md) and
[keyed prediction tensors](prediction-tensor.md) for fitting and reduction.
A fixed reducer over prediction axes is not a learned weighting method.

## Leakage-resistant evaluation

1. Define the target, endpoint, admissibility rules, grouping constraints,
   metrics and comparison protocol before examining assessment performance.
2. Supply chemically justified grouping evidence to `build_leakage_groups`.
   Overlapping constraints become transitive connected components. The
   function does not discover scaffold or similarity groups on its own.
3. Freeze grouped outer and inner splits with `build_grouped_fold_plan`,
   `build_nested_evaluation_plan` and `build_fold_assignment`. Keep entire
   leakage components on one side of each split.
4. Construct context-specific receptor eligibility from authentic source and
   co-crystal provenance. Exclude structures derived from held-out compounds
   or their linked leakage components. For inner selection, the protected set
   includes both outer assessment and inner validation components.
5. Fit preprocessing, feature selection, receptor selection, model selection
   and learned ensemble weights on the appropriate training partition only.
   Use `select_nested_outer_fold` for its supported joint and receptor-local
   selection/refit contracts. Do not select from outer assessment results.
6. Evaluate aligned predictions on the same held-out compounds. Record fold
   membership, eligibility, feature schemas, candidate configurations, seeds,
   failures and exclusions.

See [grouped nested selection](nested-selection.md) for the exact context
requirements and the [tutorials](tutorials.md) for synthetic examples. The
software checks declared identities and alignments, not the authenticity of
all upstream chemical or experimental evidence.

## Interpreting matched comparisons

For a matched two-factor comparison, hold the target, endpoint, outer fold,
assessment compounds and metric semantics fixed. Compare ligand-only versus
ligand-plus-structure information and single versus ensemble learning. For a
metric such as MAE, where smaller is better, define an improvement as reference
error minus candidate error. `decompose_fold_scores` returns the structural gain
within each learning mode, the ensemble-learning gain within each information
condition, and their interaction (structural gain with ensemble learning minus
structural gain with single learning). Positive values denote improvement.
Use a comparable single learner and an appropriate tuning budget to isolate the
learning contrast.

This factorial comparison is one available analysis, not the only research design.
Separately investigate receptor multiplicity, receptor-choice robustness or
subensemble efficiency under prespecified criteria. Do not infer either of those
properties from a structural-gain contrast alone. No default retention threshold
for a scientifically sufficient receptor subensemble is prescribed here.

`bootstrap_paired_mae_difference` resamples entire leakage components with a
shared draw for the paired predictions. It returns MAE(A) minus MAE(B) and a
percentile interval conditional on the supplied predictions and components.
This describes uncertainty in that paired contrast, not uncertainty from
retraining the entire pipeline or a calibrated individual prediction interval.
Report the number of components, coverage, effect size, interval and metric
orientation. An interval crossing zero does not establish equivalence.

## Scientific limits

The library supports conditional investigations, not guaranteed improvements.
A successful calculation, an aligned prediction vector or a passing software
test does not establish physical pose validity, external predictive validity or
biological causality. Analyze targets independently unless a separate study
justifies cross-target inference. A reduced ensemble must be evaluated using a
prospectively defined criterion, not a threshold selected after assessment.

See [citations](citations.md) for methodological context and reporting guidance.
