"""
voyage: the project's shared Python package.

Everything that more than one part of the system needs lives here, written once:
the notebooks, the training scripts, the Flask API, the Airflow DAG and the Jenkins
tests all import from this package, so they can never drift apart.

Modules
  data   load the three CSVs with fixed rules, validate them, build the trip table
"""
__version__ = "0.1.0"
