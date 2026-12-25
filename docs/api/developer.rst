Extension contracts
===================

Implement these contracts when extending the library. They are public extension points, not required steps for ordinary researchers. Keep engine-specific effects behind adapters and create fresh learner state per fit. Reducers must respect keyed identities and the declared context. The caller is responsible for label-blind reduction and authentic upstream evidence.

pyedel.docking
--------------

.. autoclass:: pyedel.docking.AutoDock4Adapter
   :members:

.. autoclass:: pyedel.docking.DockingAdapter
   :members:

.. autoclass:: pyedel.docking.DockingAdapterFactory
   :members:

.. autoclass:: pyedel.docking.DockingPreflightValidator
   :members:

.. autoclass:: pyedel.docking.GenericProvenancePreflightValidator
   :members:

.. autoclass:: pyedel.docking.VinaAdapter
   :members:

.. autofunction:: pyedel.docking.create_docking_adapter

pyedel.modeling
---------------

.. autoclass:: pyedel.modeling.ParameterisedRegressor
   :members:

.. autodata:: pyedel.modeling.PredictionReducer
   :no-value:

.. autodata:: pyedel.modeling.ReceptorSeedPolicy
   :no-value:

.. autoclass:: pyedel.modeling.Regressor
   :members:

.. autoclass:: pyedel.modeling.RegressorFactory
   :members:
