"""srbf: the symbolic-regression benchmark framework.

The Benchmark driver + model adapters + metrics for evaluating symbolic-regression models over
symbolic-data catalogs. A method with packages of its own, Flash-ANSR among them, runs as a worker in an environment of
its own, and srbf never imports them. E2E and NeSymReS are the exception: they run in srbf's own process
(:mod:`srbf.model_adapters`), with srbf installed in the method's environment.
"""
from srbf.benchmark import Benchmark
from srbf.sweep import Sweep, register_sweep_yaml, resolve_sweeps
from srbf.reporting import bootstrap_report, draw_distribution
from srbf.result_processing import compute_derived_metrics, derive_metrics
from srbf._version import package_version as _package_version

# Register the `!sweep` YAML tag on import so loading any sweep config (e.g. via the shared
# srbf.paths.load_config) parses without first needing an explicit register_sweep_yaml() call.
register_sweep_yaml()

# The version of the code that runs: a source checkout's pyproject.toml, else the installed metadata, else "unknown"
# (srbf._version). A literal fallback drifted twice: 0.6.0 at dist 0.11.1, then 0.11.1 at 0.21.0.
__version__ = _package_version(__file__, "srbf")

__all__ = [
    "Benchmark",
    "Sweep",
    "register_sweep_yaml",
    "resolve_sweeps",
    "bootstrap_report",
    "draw_distribution",
    "derive_metrics",
    "compute_derived_metrics",
]
