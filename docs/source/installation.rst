Installation
============

Use Python 3.9 or newer. Create a virtual environment in your working directory.

.. code-block:: bash

   python -m venv .venv
   source .venv/bin/activate

In PowerShell, run ``.venv\Scripts\Activate.ps1`` instead of the source command.

For a published release, run ``python -m pip install bayaml``.
For the code in a local checkout, run the following from its root.

.. code-block:: bash

   python -m pip install -e ".[dev,docs]"
   python -m pip check
   python -m bayaml registry list-models

The registry should include ``logistic_regression`` and ``linear_regression``.
If the shell cannot find ``bayaml``, use ``python -m bayaml`` with the interpreter
that installed the package. Check the imported file and version with
``python -c "import bayaml; print(bayaml.__file__, bayaml.__version__)"``.

Optional dependencies
---------------------

* For Excel input, use ``openpyxl`` for XLSX or ``xlrd`` for XLS.
* For :doc:`deployment` to ONNX, install ``skl2onnx`` and ``onnx``.
* The generated FastAPI service has a separate requirements file.

Source and release versions
---------------------------

These guides follow the main branch. The named workflow methods and
``bayaml plan`` are newer than the 0.1.6 release. To try them from source,
clone the project and install the checkout before following the guides.

.. code-block:: bash

   git clone https://github.com/adityassarode/bayaml.git
   cd bayaml
   python -m pip install -e .
   python -m bayaml plan "Use data.csv and classify species with an SVM"
