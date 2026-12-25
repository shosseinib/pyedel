Docking and execution records
=============================

Engine adapters, execution plans, scores, pose metrics, geometry, and failure records. Use engine factory functions. The external executables are not installed by the Python package. See :doc:`../error-recovery`.

.. autoclass:: pyedel.docking.AssociatedArtifactDigest
   :members:

.. autoclass:: pyedel.docking.AutoDock4ExecutionPlan
   :members:

.. autoclass:: pyedel.docking.AutoDock4Parameters
   :members:

.. py:data:: pyedel.docking.BONDI_VDW_RADII
   :type: dict[int, float]

   Bondi van der Waals radii in angstroms, keyed by atomic number.
   The mapping covers a limited set of elements (H, C, N, O, F, P, S, Cl).
   Contact screening rejects elements for which no radius is defined.
   Treat this mapping as a read-only reference in scientific workflows.

.. autoclass:: pyedel.docking.BondDeviation
   :members:

.. autoclass:: pyedel.docking.BondDeviationReport
   :members:

.. autoclass:: pyedel.docking.ClashPair
   :members:

.. autoclass:: pyedel.docking.ContactPair
   :members:

.. autoclass:: pyedel.docking.ContactResidue
   :members:

.. autoclass:: pyedel.docking.CoordinateFrameIdentity
   :members:

.. autoclass:: pyedel.docking.CoordinateLengthUnit
   :members:

.. autoclass:: pyedel.docking.DockingEngineIdentity
   :members:

.. autoclass:: pyedel.docking.DockingExecutionFailure
   :members:

.. autodata:: pyedel.docking.DockingExecutionOutcome
   :no-value:

.. autoclass:: pyedel.docking.DockingExecutionProvenance
   :members:

.. autoclass:: pyedel.docking.DockingExecutionRequest
   :members:

.. autoclass:: pyedel.docking.DockingExecutionSuccess
   :members:

.. autoclass:: pyedel.docking.DockingFailure
   :members:

.. autoclass:: pyedel.docking.DockingFailureCategory
   :members:

.. autoclass:: pyedel.docking.DockingFailureStage
   :members:

.. autoclass:: pyedel.docking.DockingInputArtifact
   :members:

.. autoclass:: pyedel.docking.DockingLoadedResult
   :members:

.. autoclass:: pyedel.docking.DockingPoseResult
   :members:

.. autoclass:: pyedel.docking.DockingPreflightFailure
   :members:

.. autoclass:: pyedel.docking.DockingPreflightGateOutcome
   :members:

.. autoclass:: pyedel.docking.DockingPreflightResult
   :members:

.. autoclass:: pyedel.docking.DockingResultIdentity
   :members:

.. autoclass:: pyedel.docking.DockingRetryDisposition
   :members:

.. autoclass:: pyedel.docking.DockingScore
   :members:

.. autoclass:: pyedel.docking.DockingScoreTerm
   :members:

.. autoclass:: pyedel.docking.DockingStudyExecutionRecord
   :members:

.. autoclass:: pyedel.docking.DockingStudyExecutionResult
   :members:

.. autoclass:: pyedel.docking.DockingStudyItem
   :members:

.. autoclass:: pyedel.docking.DockingStudyPlan
   :members:

.. autoclass:: pyedel.docking.DockingStudyResumeState
   :members:

.. autoclass:: pyedel.docking.ExecutionParameter
   :members:

.. autoclass:: pyedel.docking.ExecutionPolicy
   :members:

.. autoclass:: pyedel.docking.InputArtifactDigest
   :members:

.. autoclass:: pyedel.docking.LocalizationReport
   :members:

.. autodata:: pyedel.docking.MAX_PRODUCTION_WORKERS
   :no-value:

.. autoclass:: pyedel.docking.ModeSpread
   :members:

.. autoclass:: pyedel.docking.OutputArtifactDigest
   :members:

.. autoclass:: pyedel.docking.PolarContact
   :members:

.. autoclass:: pyedel.docking.PoseAtomCoordinate
   :members:

.. autoclass:: pyedel.docking.PoseGeometry
   :members:

.. autoclass:: pyedel.docking.PoseIdentity
   :members:

.. autoclass:: pyedel.docking.PoseLocalizationFlag
   :members:

.. autoclass:: pyedel.docking.PoseLocalizationMeasurement
   :members:

.. autoclass:: pyedel.docking.PoseLocalizationPolicy
   :members:

.. autoclass:: pyedel.docking.PoseMetric
   :members:

.. autoclass:: pyedel.docking.PoseMetricTerm
   :members:

.. autoclass:: pyedel.docking.ProductionRunResult
   :members:

.. autoclass:: pyedel.docking.ProductionRunStatus
   :members:

.. autoclass:: pyedel.docking.ProductionRunnerConfig
   :members:

.. autoclass:: pyedel.docking.ProgressEvent
   :members:

.. autoclass:: pyedel.docking.ReceptorAtom
   :members:

.. autoclass:: pyedel.docking.ReceptorContactReport
   :members:

.. autoclass:: pyedel.docking.RegionComparison
   :members:

.. autoclass:: pyedel.docking.ResourceBudget
   :members:

.. autoclass:: pyedel.docking.RuntimeConfig
   :members:

.. autoclass:: pyedel.docking.RuntimePaths
   :members:

.. autoclass:: pyedel.docking.ScoreDirection
   :members:

.. autoclass:: pyedel.docking.VinaExecutionPlan
   :members:

.. autoclass:: pyedel.docking.VinaParameters
   :members:

.. autofunction:: pyedel.docking.accumulate_study_manifest

.. autofunction:: pyedel.docking.assess_polar_contacts

.. autofunction:: pyedel.docking.assign_donor_hydrogens

.. autofunction:: pyedel.docking.bond_length_deviations

.. autofunction:: pyedel.docking.classify_pose_localization

.. autofunction:: pyedel.docking.classify_retry_disposition

.. autofunction:: pyedel.docking.classify_study_resume_state

.. autofunction:: pyedel.docking.contact_pairs

.. autofunction:: pyedel.docking.create_autodock4_adapter

.. autofunction:: pyedel.docking.create_retry_study_item

.. autofunction:: pyedel.docking.create_vina_adapter

.. autofunction:: pyedel.docking.execute_docking_study

.. autofunction:: pyedel.docking.execute_with_preflight

.. autofunction:: pyedel.docking.mode_spread

.. autofunction:: pyedel.docking.pairwise_pose_rmsd

.. autofunction:: pyedel.docking.pose_centroid

.. autofunction:: pyedel.docking.pose_localization

.. autofunction:: pyedel.docking.read_receptor_pdbqt_atoms

.. autofunction:: pyedel.docking.receptor_contacts

.. autofunction:: pyedel.docking.region_comparison

.. autofunction:: pyedel.docking.residues_within

.. autofunction:: pyedel.docking.run_production_study

.. autofunction:: pyedel.docking.sensitivity_pose_ids

.. autofunction:: pyedel.docking.signed_tetrahedral_volume

.. autofunction:: pyedel.docking.validate_study_retry_requests
