Install Bayaml
==============

These guides follow the GitHub main branch. Use the checkout for
``plan_workflow``, ``train_and_evaluate``, ``compare_models``,
``tune_threshold``, and ``bayaml plan``. The published 0.1.6 release
predates these features. Both installations can report the same version,
so check the imported path and methods when switching between them.

Install the current checkout
----------------------------

Start with Python 3.9 or newer and Git. If you already cloned the repository,
open its root directory and skip the first two commands.

.. code-block:: bash

   git clone https://github.com/adityassarode/bayaml.git
   cd bayaml
   python -m venv .venv

.. tab-set::

   .. tab-item:: macOS and Linux

      .. code-block:: bash

         source .venv/bin/activate
         python -m pip install -e .

   .. tab-item:: Windows PowerShell

      .. code-block:: powershell

         .\.venv\Scripts\Activate.ps1
         python -m pip install -e .

The editable installation uses the Python files in your checkout. Keep
that directory in place. You can run examples from another writable
directory to keep reports separate from source files.

Check your installation
-----------------------

.. code-block:: bash

   python -m pip check
   python -c "import bayaml; print(bayaml.__file__, bayaml.Project.plan_workflow)"
   python -m bayaml registry list-models

The path should point into your checkout. The model list includes
``random_forest_classifier`` and ``linear_regression``. If the shell
cannot find ``bayaml``, use ``python -m bayaml`` with the same interpreter.
In a notebook, restart the kernel after changing installations.

Continue to :doc:`quickstart`. The dataset ships with scikit-learn.

Optional dependencies
---------------------

Install extras from the repository root in the active environment.

.. list-table::
   :header-rows: 1

   * - Goal
     - Command
   * - Read Excel workbooks
     - ``python -m pip install -e ".[excel]"``
   * - Export supported estimators to ONNX
     - ``python -m pip install -e ".[onnx]"``
   * - Run tests and build these guides
     - ``python -m pip install -e ".[dev,docs]"``

The generated :doc:`FastAPI application <deployment>` has a separate
requirements file.

Install the published release
-----------------------------

For projects that use the released API, run ``python -m pip install bayaml``
in a separate environment outside the checkout. See the
`package history <https://pypi.org/project/bayaml/#history>`_ for available versions.
