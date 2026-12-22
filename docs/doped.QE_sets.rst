doped.QE_sets
=================================================

The files below define the default ``pw.x`` input settings used by ``doped`` for ``Quantum ESPRESSO``
calculations, and are located in the `QE_sets`_ folder of the ``doped`` GitHub repository. Each is loaded as the
module-level dictionary in :mod:`~doped.io.espresso.inputs` linked below, and any of its settings can be overridden
with the ``user_control_settings``, ``user_system_settings``, ``user_electron_settings``, ``user_ions_settings``
and ``user_cell_settings`` arguments (one per ``pw.x`` namelist) of the espresso input sets (e.g.
:class:`~doped.io.espresso.inputs.DefectsSet`). The defect-specific defaults (``tot_charge``, ``nosym``,
Gaussian smearing, ``tot_magnetization`` and ``nstep``) are set by
:class:`~doped.io.espresso.inputs.DefectDictSet` on top of these (see :doc:`Supported_Codes`).

.. _QE_Convergence_set.yaml:

``QE_Convergence_set.yaml``
-------------------------------------------------
Base (semi-local DFT) settings for defect, bulk and competing phase calculations; loaded as
:data:`~doped.io.espresso.inputs.default_qe_set`.

.. literalinclude:: ../doped/io/espresso/QE_sets/QE_Convergence_set.yaml
   :language: yaml

.. _HSE_set.yaml:

``HSE_set.yaml``
-------------------------------------------------
Base settings for HSE06 hybrid DFT calculations (with ``use_hse=True``); loaded as
:data:`~doped.io.espresso.inputs.default_qe_HSE_set`.

.. literalinclude:: ../doped/io/espresso/QE_sets/HSE_set.yaml
   :language: yaml

.. _QE_PSEUDO_LIBRARY.json:

``QE_PSEUDO_LIBRARY.json``
-------------------------------------------------
The default pseudopotential filename for each element (written to the ``ATOMIC_SPECIES`` card; overridden with
``pseudo_map``), with its type and recommended ``ecutwfc``/``ecutrho`` cutoffs (in Ry); the filenames are loaded as
:data:`~doped.io.espresso.inputs.QE_PSEUDO_LIBRARY`. No pseudopotential files are included with ``doped``; these
are looked for in ``pseudo_dir``.

.. literalinclude:: ../doped/io/espresso/QE_sets/QE_PSEUDO_LIBRARY.json
   :language: json

.. _QE_sets:
   https://github.com/SMTG-Bham/doped/tree/main/doped/io/espresso/QE_sets
