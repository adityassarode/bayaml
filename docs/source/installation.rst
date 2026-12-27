Install Bayaml
==============

In your Python environment, run this command in a terminal.

.. code-block:: bash

   pip install bayaml

This installs the Python library, the ``bayaml`` command, and the dependencies
used by the :doc:`quickstart <quickstart>`. You need Python 3.9 or newer.
The quickstart uses a dataset bundled with scikit-learn.

Check your installation
-----------------------

.. code-block:: bash

   bayaml info
   bayaml registry list-models

The first command prints the installed version. The second lists the
available estimators. These guides use Bayaml 0.2.0 or newer. To update
an earlier version, run ``pip install --upgrade bayaml``.

If your terminal cannot find ``bayaml``, run ``python -m bayaml info``.
If Python cannot import the package, use ``python -m pip install bayaml``
with the interpreter you use for your project.

Use a virtual environment
-------------------------

To keep dependencies separate for each project, create and activate a
virtual environment before installing Bayaml.

.. tab-set::

   .. tab-item:: macOS and Linux

      .. code-block:: bash

         python3 -m venv .venv
         source .venv/bin/activate
         pip install bayaml

   .. tab-item:: Windows PowerShell

      .. code-block:: powershell

         py -m venv .venv
         .\.venv\Scripts\Activate.ps1
         pip install bayaml

   .. tab-item:: Jupyter

      In a notebook cell, install Bayaml in the active kernel.

      .. code-block:: text

         %pip install bayaml

      Restart the kernel if it already imported an earlier version.

Optional dependencies
---------------------

.. list-table::
   :header-rows: 1

   * - Goal
     - Command
   * - Read Excel workbooks
     - ``pip install "bayaml[excel]"``
   * - Export supported estimators to ONNX
     - ``pip install "bayaml[onnx]"``

The generated :doc:`FastAPI application <deployment>` has a separate
requirements file.

Run the examples
----------------

The :doc:`quickstart <quickstart>` and :doc:`CLI tutorial <cli>` work in any writable
directory. For examples that use separate scripts or templates,
`download the example files <https://github.com/adityassarode/bayaml/archive/refs/heads/main.zip>`_
and extract the ZIP. Run the commands in the example’s README using
the same environment where you installed Bayaml.

To work on Bayaml itself, see the
`contributor guide <https://github.com/adityassarode/bayaml/blob/main/CONTRIBUTING.md>`_.
