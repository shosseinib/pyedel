Regression and Ensemble Learning
================================

Modeling matrices, candidate factories, fitted predictions and keyed receptor/member reductions. Optional boosting factories require the boosting extra when used. See :doc:`../prediction-tensor` and :doc:`../receptor-ensemble`.

.. autoclass:: pyedel.modeling.AdaBoostRegressorFactory
   :members:

.. autoclass:: pyedel.modeling.AlignedRegressionData
   :members:

.. autoclass:: pyedel.modeling.AxisPredictions
   :members:

.. autoclass:: pyedel.modeling.BaggingRegressorFactory
   :members:

.. autoclass:: pyedel.modeling.CandidateConfigurationIdentity
   :members:

.. autoclass:: pyedel.modeling.CandidateMatrix
   :members:

.. autoclass:: pyedel.modeling.DecisionTreeRegressorFactory
   :members:

.. autoclass:: pyedel.modeling.ExtraTreesRegressorFactory
   :members:

.. autoclass:: pyedel.modeling.FittedAveragingRegressor
   :members:

.. autoclass:: pyedel.modeling.FittedLearnerIdentity
   :members:

.. autoclass:: pyedel.modeling.FittedStackingRegressor
   :members:

.. autoclass:: pyedel.modeling.FittedSuperLearner
   :members:

.. autoclass:: pyedel.modeling.Fold
   :members:

.. autoclass:: pyedel.modeling.FoldPlan
   :members:

.. autoclass:: pyedel.modeling.GradientBoostingRegressorFactory
   :members:

.. autoclass:: pyedel.modeling.LearnerCandidate
   :members:

.. autoclass:: pyedel.modeling.LightGBMRegressorFactory
   :members:

.. autoclass:: pyedel.modeling.ModelingMatrix
   :members:

.. autoexception:: pyedel.modeling.OptionalDependencyError

.. autoclass:: pyedel.modeling.OutOfFoldPredictionMatrix
   :members:

.. autoclass:: pyedel.modeling.PredictionCell
   :members:

.. autoclass:: pyedel.modeling.PredictionTensor
   :members:

.. autoclass:: pyedel.modeling.PredictionVector
   :members:

.. autoclass:: pyedel.modeling.RandomForestRegressorFactory
   :members:

.. autoclass:: pyedel.modeling.ReceptorEnsemblePrediction
   :members:

.. autoclass:: pyedel.modeling.ReceptorFitReceipt
   :members:

.. autoclass:: pyedel.modeling.ReceptorLearner
   :members:

.. autoexception:: pyedel.modeling.ReceptorMemberError

.. autoclass:: pyedel.modeling.ReceptorView
   :members:

.. autoclass:: pyedel.modeling.RegressionTarget
   :members:

.. autoclass:: pyedel.modeling.SubspaceBaggingRegressor
   :members:

.. autoclass:: pyedel.modeling.SubspaceLayout
   :members:

.. autoclass:: pyedel.modeling.SubspaceSpec
   :members:

.. autoclass:: pyedel.modeling.XGBoostRegressorFactory
   :members:

.. autofunction:: pyedel.modeling.align_regression_target

.. autofunction:: pyedel.modeling.build_oof_predictions

.. autofunction:: pyedel.modeling.fit_averaging_regressor

.. autofunction:: pyedel.modeling.fit_predict_receptor_ensemble

.. autofunction:: pyedel.modeling.fit_stacking_regressor

.. autofunction:: pyedel.modeling.fit_super_learner

.. autofunction:: pyedel.modeling.materialize_modeling_matrix

.. autofunction:: pyedel.modeling.uniform_mean

.. autofunction:: pyedel.modeling.validate_receptor_views

Regularized MAE stacking
------------------------

These procedures fit on aligned out-of-fold predictions for training compounds.
The scalar gate is an empirical midrank fitted to training descriptors.
Held-out predictions must use the same learner order and aligned descriptor
identities. The returned receipt contains the objective, certificate lower
bound, optimality gap, and solver iteration count.

.. autofunction:: pyedel.modeling.fit_regularized_mae_stacking
.. autofunction:: pyedel.modeling.fit_scalar_gated_mae_stacking
.. autoclass:: pyedel.modeling.FittedRegularizedMAEStacking
   :members:
.. autoclass:: pyedel.modeling.FittedScalarGatedMAEStacking
   :members:
.. autoclass:: pyedel.modeling.EmpiricalMidrankTransform
   :members:

Fold-local feature policies
---------------------------

Estimate the retained columns and population standard deviation on training
rows. Use explicit feature groups for the width correction and mixed kernel.
The block-policy wrapper accepts any compatible PyEDEL regressor factory.

.. autoclass:: pyedel.modeling.BlockFeaturePolicy
   :members:
.. autoclass:: pyedel.modeling.BlockRegressorFactory
   :members:
.. autoclass:: pyedel.modeling.BlockStandardizer
   :members:
.. autofunction:: pyedel.modeling.fit_block_standardizer
.. autofunction:: pyedel.modeling.binary_tanimoto_kernel
.. autofunction:: pyedel.modeling.rbf_kernel
.. autofunction:: pyedel.modeling.ordered_tensor_values

.. autoclass:: pyedel.modeling.RidgeRegressorFactory
.. autoclass:: pyedel.modeling.KernelRidgeRegressorFactory
.. autoclass:: pyedel.modeling.SupportVectorRegressorFactory
.. autoclass:: pyedel.modeling.ElasticNetRegressorFactory
.. autoclass:: pyedel.modeling.PartialLeastSquaresRegressorFactory
.. autoclass:: pyedel.modeling.NearestNeighborsRegressorFactory
