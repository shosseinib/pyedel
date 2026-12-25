Public API reference
====================

Use the curated scientific subpackage imports, not arbitrary implementation
modules. These reference pages use the installed package's signatures and
docstrings. The current development surface is not a promise of future
backward compatibility. The reference does not certify external tool behavior,
data provenance, or scientific efficacy.

Researcher API
--------------

Domain identities, operations and returned records, ordered by scientific
workflow. Concrete types and schemas are documented alongside functions.
Use factory functions rather than constructing implementation-specific
adapter objects directly.

.. toctree::
   :maxdepth: 1

   data
   receptors
   prep
   docking
   features
   modeling
   evaluation

Developer API
-------------

Extension contracts for implementing compatible engines, preflight validators,
learners, and reducers. The audience distinction is documentary, not a new
namespace or a change to the export contract.

.. toctree::
   :maxdepth: 1

   developer

Private implementation details, experimental scripts and non-exported
engine parser internals are outside this reference. A name exposed through a
public result's signature is not necessarily a supported construction entry
point. For upstream prerequisites see :doc:`../environments`.
