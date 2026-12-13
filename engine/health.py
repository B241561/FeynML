"""
Startup health check for the analysis engines.

The engines guard their own imports, so a missing dependency (for example a
folder left out of the desktop bundle) disables them silently. This loads
each one and reports which failed. It does not change the guards.
"""

import importlib
import logging

ENGINES = {
    'calibration_engine': 'Calibration',
    'leakage_engine': 'Leakage',
    'fairness_engine': 'Fairness',
    'drift_engine': 'Drift',
    'label_noise_engine': 'Label Noise',
    'missing_data_engine': 'Missing Data',
    'slicer_engine': 'Slice Analysis',
    'causal_engine': 'Causal',
    'explainability_engine': 'Explainability',
}
# Other modules that must import in every build: module -> display name
MODULES = {
    'engine.codebase.ingest': 'Codebase Ingestion',
    'engine.codebase.mapper': 'Codebase Mapper',
    'engine.codebase.rules': 'Codebase Rules',
    'engine.codebase.error_locator': 'Error Locator',
    'engine.codebase.investigator': 'Codebase Investigator',
    'engine.codebase.pipeline': 'Codebase Pipeline',
    'engine.codebase.cli': 'feynml-check CLI',
    'engine.llm.groq_client': 'Groq Client',
    'engine.proof.test_generator': 'Test Generator',
    'engine.evidence.models': 'Evidence Model',
    'engine.evidence.builder': 'Evidence Builder',
    'engine.evidence.report': 'Evidence Report',
    'engine.monitoring.registry': 'Model Registry',
    'engine.monitoring.compare': 'Prediction Comparison',
    'engine.monitoring.batch': 'Batch Monitoring',
    'engine.monitoring.scheduler': 'Scheduler',
    'engine.memory': 'Failure Memory',
    'engine.update_check': 'Update Check',
    'engine.logging_setup': 'Logging',
}
# Code-execution modules: checked (imported) only in the desktop edition, because
# the web server must never import them.
DESKTOP_MODULES = {
    'engine.proof.runner': 'Proof Runner',
    'engine.proof.verifier': 'Fix Verifier',
}


# Optional packages behind their own try/except guards. A missing one only
# reduces what an engine can do, so it never raises the warning banner.
# feature name -> modules that must all import
OPTIONAL_FEATURES = {
    'Confident-learning label noise (cleanlab)': ('cleanlab.filter',),
    'Fairlearn fairness cross-check (fairlearn)': ('fairlearn.metrics',),
    'DoWhy causal analysis (dowhy)': ('dowhy',),
    'Causal graphs (networkx)': ('networkx',),
    'Instrumental variables, VIF and MICE (statsmodels)': (
        'statsmodels.api', 'statsmodels.imputation.mice',
        'statsmodels.stats.outliers_influence'),
    'SHAP explanations (shap)': ('shap',),
    'UMAP error projection (umap)': ('umap',),
    'Direct PDF download (xhtml2pdf)': ('xhtml2pdf',),
    'LLM-written AI Investigator text (google-genai)': ('google.genai',),
}


def check_engines(logger=None, desktop=False):
    """Return {engine display name: error message} for engines that failed."""
    logger = logger or logging.getLogger(__name__)
    failures = {}
    for module_name, label in ENGINES.items():
        try:
            module = importlib.import_module(f'engine.modules.{module_name}')
            if getattr(module, '_MODULES_LOADED', True):
                continue
            error = getattr(module, '_IMPORT_ERROR', 'dependencies failed to import')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        failures[label] = error
        logger.error('ENGINE_LOAD_FAILED engine=%s error=%s', label, error)
    for module_name, label in {**MODULES, **(DESKTOP_MODULES if desktop else {})}.items():
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            failures[label] = f'{type(exc).__name__}: {exc}'
            logger.error('ENGINE_LOAD_FAILED engine=%s error=%s', label, failures[label])
    return failures


def check_optional_features(logger=None):
    """Return the names of optional features whose packages will not import."""
    logger = logger or logging.getLogger(__name__)
    missing = []
    for feature, modules in OPTIONAL_FEATURES.items():
        try:
            for name in modules:
                importlib.import_module(name)
        except Exception as exc:
            missing.append(feature)
            logger.warning('OPTIONAL_FEATURE_MISSING feature=%s error=%s: %s',
                           feature, type(exc).__name__, exc)
    return missing
