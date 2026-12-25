Molecular preparation
=====================

Prepared structures, explicit chemical states and provenance. Operations requiring RDKit or Meeko need the preparation or cheminformatics extra as appropriate. See :doc:`../environments`.

.. autoclass:: pyedel.prep.AltlocChoice
   :members:

.. autoclass:: pyedel.prep.AltlocPlan
   :members:

.. autoclass:: pyedel.prep.AltlocPolicy
   :members:

.. autoclass:: pyedel.prep.AltlocPreparationContext
   :members:

.. autoclass:: pyedel.prep.AltlocSelection
   :members:

.. autoclass:: pyedel.prep.AtomIdentityMapping
   :members:

.. autoclass:: pyedel.prep.AtomMappingResult
   :members:

.. autoclass:: pyedel.prep.AtomRecord
   :members:

.. autoclass:: pyedel.prep.CTerminalState
   :members:

.. autoclass:: pyedel.prep.ChemicalState
   :members:

.. autoclass:: pyedel.prep.DonorAcetylation
   :members:

.. autoclass:: pyedel.prep.EnumerationOrder
   :members:

.. autoclass:: pyedel.prep.EnumerationResult
   :members:

.. autoclass:: pyedel.prep.EnumerationStatus
   :members:

.. autoexception:: pyedel.prep.GeometryError

.. autoclass:: pyedel.prep.LigandPreparationRequest
   :members:

.. autoclass:: pyedel.prep.ModifiedResidueExpectation
   :members:

.. autoclass:: pyedel.prep.NTerminalState
   :members:

.. autoclass:: pyedel.prep.PilotInputSet
   :members:

.. autoclass:: pyedel.prep.PilotJob
   :members:

.. autoclass:: pyedel.prep.PreparationCheck
   :members:

.. autoclass:: pyedel.prep.PreparationProvenance
   :members:

.. autoclass:: pyedel.prep.PreparationStatus
   :members:

.. autoclass:: pyedel.prep.PreparedChemicalState
   :members:

.. autoclass:: pyedel.prep.PreparedLigand
   :members:

.. autoclass:: pyedel.prep.PreparedReceptor
   :members:

.. autoclass:: pyedel.prep.QualifiedReceptorInput
   :members:

.. autoclass:: pyedel.prep.ReceptorExpectations
   :members:

.. autoclass:: pyedel.prep.ReceptorPreparationRequest
   :members:

.. autoclass:: pyedel.prep.ResidueKey
   :members:

.. autoclass:: pyedel.prep.ResidueTemplateAssignment
   :members:

.. autoclass:: pyedel.prep.StandardizationResult
   :members:

.. autoclass:: pyedel.prep.StandardizationStatus
   :members:

.. autoclass:: pyedel.prep.TemplatePolicy
   :members:

.. autoclass:: pyedel.prep.TerminalChemistry
   :members:

.. autofunction:: pyedel.prep.assign_residue_templates

.. autofunction:: pyedel.prep.build_pilot_input_set

.. autofunction:: pyedel.prep.canonical_digest

.. autofunction:: pyedel.prep.construct_donor_acetylation

.. autofunction:: pyedel.prep.count_short_contacts

.. autofunction:: pyedel.prep.enumerate_chemical_states

.. autofunction:: pyedel.prep.enumerate_protonation_states

.. autofunction:: pyedel.prep.enumerate_tautomers

.. autofunction:: pyedel.prep.file_sha256

.. autofunction:: pyedel.prep.load_prepared_receptor

.. autofunction:: pyedel.prep.map_prepared_to_source

.. autofunction:: pyedel.prep.meeko_template_argument

.. autofunction:: pyedel.prep.plan_alternate_locations

.. autofunction:: pyedel.prep.prepare_ligand

.. autofunction:: pyedel.prep.prepare_ligand_from_sdf

.. autofunction:: pyedel.prep.prepare_receptor

.. autofunction:: pyedel.prep.select_alternate_locations

.. autofunction:: pyedel.prep.select_from_altloc_plan

.. autofunction:: pyedel.prep.standardize_smiles

.. autofunction:: pyedel.prep.validate_terminal_atom_inventory

.. autofunction:: pyedel.prep.write_manifest
