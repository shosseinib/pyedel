Evaluation and leakage control
==============================

Grouped folds, nested selection, compatible labels, matched masks and metrics. The caller supplies authentic identities, provenance and fold-local inputs. See :doc:`../nested-selection`.

.. autodata:: pyedel.evaluation.BAGGING_ESTIMATORS
   :no-value:

.. autodata:: pyedel.evaluation.BASELINE_REGISTRY
   :no-value:

.. autoexception:: pyedel.evaluation.BaselineError

.. autoclass:: pyedel.evaluation.BaselineFamily
   :members:

.. autoclass:: pyedel.evaluation.BaselinePrediction
   :members:

.. autoclass:: pyedel.evaluation.BaselineReadiness
   :members:

.. autoclass:: pyedel.evaluation.BaselineRun
   :members:

.. autoclass:: pyedel.evaluation.BaselineSpec
   :members:

.. autoclass:: pyedel.evaluation.CompleteCaseMask
   :members:

.. autoclass:: pyedel.evaluation.CompoundGrouping
   :members:

.. autoclass:: pyedel.evaluation.ContextCandidatePredictions
   :members:

.. autoclass:: pyedel.evaluation.EvaluationCell
   :members:

.. autoclass:: pyedel.evaluation.EvaluationInformation
   :members:

.. autoclass:: pyedel.evaluation.EvaluationLearningMode
   :members:

.. autoclass:: pyedel.evaluation.ExecutionObservation
   :members:

.. autoclass:: pyedel.evaluation.FoldAssignment
   :members:

.. autoclass:: pyedel.evaluation.FoldGainDecomposition
   :members:

.. autoclass:: pyedel.evaluation.FoldScore
   :members:

.. autoclass:: pyedel.evaluation.FoldSelection
   :members:

.. autoclass:: pyedel.evaluation.GroupedDifferenceEstimate
   :members:

.. autoclass:: pyedel.evaluation.GroupingAxis
   :members:

.. autoclass:: pyedel.evaluation.GroupingConstraint
   :members:

.. autoclass:: pyedel.evaluation.JointFitReceipt
   :members:

.. autoclass:: pyedel.evaluation.JointSelectionContext
   :members:

.. autoclass:: pyedel.evaluation.LabelAggregation
   :members:

.. autoexception:: pyedel.evaluation.LabelCompatibilityError

.. autoclass:: pyedel.evaluation.LeakageGroup
   :members:

.. autoclass:: pyedel.evaluation.MatchedCompleteCaseMask
   :members:

.. autoclass:: pyedel.evaluation.MemberAssignment
   :members:

.. autoclass:: pyedel.evaluation.MetricDirection
   :members:

.. autoclass:: pyedel.evaluation.MetricScores
   :members:

.. autoclass:: pyedel.evaluation.MetricSpec
   :members:

.. autoclass:: pyedel.evaluation.MissingnessPolicy
   :members:

.. autoclass:: pyedel.evaluation.NestedEvaluationFold
   :members:

.. autoclass:: pyedel.evaluation.NestedEvaluationPlan
   :members:

.. autoclass:: pyedel.evaluation.NestedSelectionResult
   :members:

.. autoclass:: pyedel.evaluation.ObservationStatus
   :members:

.. autoclass:: pyedel.evaluation.OperationalLabelSet
   :members:

.. autoclass:: pyedel.evaluation.PredictionLabel
   :members:

.. autoclass:: pyedel.evaluation.ReceptorSelectionContext
   :members:

.. autoclass:: pyedel.evaluation.SelectionCandidate
   :members:

.. autoclass:: pyedel.evaluation.SelectionScore
   :members:

.. autodata:: pyedel.evaluation.TREE_CANDIDATES
   :no-value:

.. autoclass:: pyedel.evaluation.TreeCandidate
   :members:

.. autofunction:: pyedel.evaluation.alignment_signature

.. autofunction:: pyedel.evaluation.blocked_baselines

.. autofunction:: pyedel.evaluation.bootstrap_paired_mae_difference

.. autofunction:: pyedel.evaluation.build_complete_case_mask

.. autofunction:: pyedel.evaluation.build_fold_assignment

.. autofunction:: pyedel.evaluation.build_grouped_fold_plan

.. autofunction:: pyedel.evaluation.build_leakage_groups

.. autofunction:: pyedel.evaluation.build_matched_complete_case_mask

.. autofunction:: pyedel.evaluation.build_nested_evaluation_plan

.. autofunction:: pyedel.evaluation.build_operational_labels

.. autofunction:: pyedel.evaluation.decompose_fold_scores

.. autofunction:: pyedel.evaluation.executable_baselines

.. autofunction:: pyedel.evaluation.execute_ligand_only_baselines

.. autofunction:: pyedel.evaluation.metric_improvement

.. autofunction:: pyedel.evaluation.pki_from_concentration

.. autofunction:: pyedel.evaluation.pooled_metrics

.. autofunction:: pyedel.evaluation.score_predictions

.. autofunction:: pyedel.evaluation.select_nested_outer_fold

.. autofunction:: pyedel.evaluation.validate_registry

.. autofunction:: pyedel.evaluation.verify_fold_assignment

Ordered receptor-local selection
---------------------------------

.. autofunction:: pyedel.evaluation.pooled_tensor_mae
.. autofunction:: pyedel.evaluation.select_shared_candidates
.. autoclass:: pyedel.evaluation.SharedCandidateSelection
