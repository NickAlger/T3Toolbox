Design notes
============

The design rationale behind the library, written for **users**: why each format and convention is
the way it is, what each operation guarantees, and how to choose between alternatives. (Notes for
people *modifying* the library live in the :doc:`contributor_guide`.)

Core design
-----------

.. toctree::
   :maxdepth: 1

   tiers_and_preconditions
   frame_variations
   tangent_space_dimension
   segments
   boundary_legs
   batching_and_stacking
   grouped_contractions
   entries_apply_probe
   sampling_variables
   transposes
   t3m_methods
   fitting_and_optimization
   weighting
   sharing
   numerical_contracts
   retraction_order
   rank_continuation
   aligned_augmented_frame
   naming_conventions
   reading_signatures
   type_patterns

T3-SVD
------

.. toctree::
   :maxdepth: 1

   t3svd_minimal_ranks

The uniform layer
-----------------

.. toctree::
   :maxdepth: 1

   uniform_equivalence_contract
   uniform_ranks_and_varieties
   uniform_supercore_layout
   uniform_masks_vs_ranks
   uniform_backend_jit_recipe
