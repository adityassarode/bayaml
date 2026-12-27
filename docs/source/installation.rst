Install Bayaml
==============

Use Python 3.9 or newer. The workflow previews, model comparisons, and
threshold tuning examples require Bayaml 0.2.0 or later.

Install from PyPI
-----------------

In a virtual environment, install the library and command-line interface
with the same Python interpreter you use for your project.

.. code-block:: bash

   python -m pip install --upgrade "bayaml>=0.2.0"
   python -m bayaml info

The :doc:`digits quickstart <quickstart>` uses data included with
scikit-learn. If your package index still lists 0.1.6, or you need the
repository’s ``examples/`` directory, install from source below.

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

For an editable installation, the path should point into your checkout.
The model list includes
``random_forest_classifier`` and ``linear_regression``. If the shell
cannot find ``bayaml``, use ``python -m bayaml`` with the same interpreter.
In a notebook, restart the kernel after changing installations.

Continue to :doc:`quickstart`. The dataset ships with scikit-learn.

Optional dependencies
---------------------

For the PyPI package, use ``python -m pip install "bayaml[excel]"`` or
``python -m pip install "bayaml[onnx]"``. For a checkout, run the
following commands from the repository root.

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
