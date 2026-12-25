Feature representation and projection
=====================================

Ligand-only and receptor-dependent representations, including fixed schemas. CDK2 ATP-site constants are target-specific reference definitions, not universal pocket policies. RDKit operations require the appropriate extra.

.. autodata:: pyedel.features.ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2
   :no-value:

.. py:data:: pyedel.features.ATP_SITE_RESIDUES
   :type: tuple[ResidueKey, ...]

   CDK2 ATP-site reference residue set. Use an explicit site selection for other targets.

.. autodata:: pyedel.features.AUTODOCK4_FOUNDATION4_V1
   :no-value:

.. autoclass:: pyedel.features.AggregatedStructuralFeature
   :members:

.. autoclass:: pyedel.features.AtpSiteFeatureMatrix
   :members:

.. autoclass:: pyedel.features.AtpSiteFeatureRecord
   :members:

.. autoexception:: pyedel.features.AtpSiteGeometryError

.. autodata:: pyedel.features.CDK2_ATP_SITE_SELECTION
   :no-value:

.. autoclass:: pyedel.features.CompoundFeatureRepresentation
   :members:

.. autoclass:: pyedel.features.CoverageLedger
   :members:

.. autodata:: pyedel.features.DEFAULT_CONTACT_CUTOFF_ANGSTROM
   :no-value:

.. autodata:: pyedel.features.FOUNDATION8_V1
   :no-value:

.. autodata:: pyedel.features.FeatureCoordinate
   :no-value:

.. autoclass:: pyedel.features.FeatureFamily
   :members:

.. autoexception:: pyedel.features.FeatureProjectionError

.. autoclass:: pyedel.features.FeatureSchema
   :members:

.. autoclass:: pyedel.features.FeatureSourceKind
   :members:

.. autoclass:: pyedel.features.FeatureTerm
   :members:

.. autodata:: pyedel.features.FeatureValue
   :no-value:

.. autoclass:: pyedel.features.FingerprintMatrix
   :members:

.. autoclass:: pyedel.features.FingerprintSpec
   :members:

.. autoclass:: pyedel.features.FlattenedFeatureVector
   :members:

.. autoclass:: pyedel.features.FoundationLigandValues
   :members:

.. autoclass:: pyedel.features.FoundationReceptorRecord
   :members:

.. autoclass:: pyedel.features.FoundationReceptorValues
   :members:

.. py:data:: pyedel.features.HINGE_RESIDUES
   :type: tuple[ResidueKey, ...]

   CDK2 hinge reference residue set. Use an explicit hinge selection for other targets.

.. autodata:: pyedel.features.LEGACY14_V1
   :no-value:

.. autoclass:: pyedel.features.LigandFeatureCoordinate
   :members:

.. autoclass:: pyedel.features.LigandFeatureVector
   :members:

.. autodata:: pyedel.features.MORGAN_V1
   :no-value:

.. autoclass:: pyedel.features.PoseSiteMeasurement
   :members:

.. autoclass:: pyedel.features.ReceptorBlockPlan
   :members:

.. autoclass:: pyedel.features.ReceptorFeatureCoordinate
   :members:

.. autoclass:: pyedel.features.ReceptorFeatureVector
   :members:

.. autoclass:: pyedel.features.ReceptorSiteGeometry
   :members:

.. autoclass:: pyedel.features.RepresentationProvenance
   :members:

.. autoclass:: pyedel.features.ScoreStability
   :members:

.. autoclass:: pyedel.features.SeedObservation
   :members:

.. autoclass:: pyedel.features.SeedSiteObservation
   :members:

.. autoclass:: pyedel.features.SiteResidueSelection
   :members:

.. autoclass:: pyedel.features.StructuralMeasurementStatus
   :members:

.. autodata:: pyedel.features.VINA_AFFINITY_SEED_MEDIAN
   :no-value:

.. autodata:: pyedel.features.VINA_AFFINITY_SEED_MEDIAN_V1
   :no-value:

.. autodata:: pyedel.features.VINA_AFFINITY_V1
   :no-value:

.. autofunction:: pyedel.features.aggregate_seed_scores

.. autofunction:: pyedel.features.build_early_fusion_view

.. autofunction:: pyedel.features.build_ligand_only_view

.. autofunction:: pyedel.features.build_receptor_expert_views

.. autofunction:: pyedel.features.extract_atp_site_matrix

.. autofunction:: pyedel.features.group_executions_by_receptor

.. autofunction:: pyedel.features.load_receptor_site_geometry

.. autofunction:: pyedel.features.materialize_fingerprints

.. autofunction:: pyedel.features.measure_pose_site_geometry

.. autofunction:: pyedel.features.morgan_tanimoto_matrix

.. autofunction:: pyedel.features.project_atp_site_features

.. autofunction:: pyedel.features.project_autodock4_foundation4

.. autofunction:: pyedel.features.project_rdkit_foundation8

.. autofunction:: pyedel.features.project_rdkit_legacy14

.. autofunction:: pyedel.features.project_supplied_foundation_ligand

.. autofunction:: pyedel.features.project_supplied_foundation_receptor

.. autofunction:: pyedel.features.project_supplied_foundation_representation

.. autofunction:: pyedel.features.project_vina_affinity

.. autofunction:: pyedel.features.select_receptor_subspace
