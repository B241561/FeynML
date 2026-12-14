# -*- mode: python ; coding: utf-8 -*-
"""
FeynML PyInstaller Specification
================================
Configuration for building FeynML as a portable Windows desktop application.
"""

import sys
from pathlib import Path
import os

# Get the project root directory - use current working directory since __file__ is not available in spec
ROOT_DIR = Path.cwd()

block_cipher = None

# Collect numpy binaries manually
import numpy
numpy_dir = Path(numpy.__file__).parent
numpy_binaries = []
numpy_datas = []
if (numpy_dir.parent / 'numpy.libs').exists():
    numpy_libs_dir = numpy_dir.parent / 'numpy.libs'
    for dll_file in numpy_libs_dir.glob('*.dll'):
        numpy_binaries.append((str(dll_file), 'numpy.libs'))

# Collect scipy binaries manually
import scipy
scipy_dir = Path(scipy.__file__).parent
scipy_binaries = []
scipy_datas = []
if (scipy_dir.parent / 'scipy.libs').exists():
    scipy_libs_dir = scipy_dir.parent / 'scipy.libs'
    for dll_file in scipy_libs_dir.glob('*.dll'):
        scipy_binaries.append((str(dll_file), 'scipy.libs'))

a = Analysis(
    ['desktop/desktop_app.py'],
    pathex=[str(ROOT_DIR)],
    binaries=numpy_binaries + scipy_binaries,
    datas=[
        # Webapp templates
        (str(ROOT_DIR / 'webapp' / 'templates'), 'webapp/templates'),
        # Webapp static files
        (str(ROOT_DIR / 'webapp' / 'static'), 'webapp/static'),
        # Engine modules
        (str(ROOT_DIR / 'engine'), 'engine'),
        # Engine implementations loaded from scratch/ at runtime
        (str(ROOT_DIR / 'scratch'), 'scratch'),
        # Desktop package
        (str(ROOT_DIR / 'desktop'), 'desktop'),
        # Numpy data
        *numpy_datas,
        # Scipy data
        *scipy_datas,
    ],
    hiddenimports=[
        'webapp.app',
        'engine.codebase',
        'engine.codebase.ingest',
        'engine.codebase.mapper',
        'engine.codebase.rules',
        'engine.codebase.error_locator',
        'engine.codebase.investigator',
        'engine.codebase.pipeline',
        'engine.codebase.cli',
        'engine.llm',
        'engine.llm.groq_client',
        'engine.proof',
        'engine.proof.test_generator',
        'engine.proof.runner',
        'engine.proof.verifier',
        'engine.evidence',
        'engine.evidence.models',
        'engine.evidence.builder',
        'engine.evidence.report',
        'engine.monitoring',
        'engine.monitoring.registry',
        'engine.monitoring.compare',
        'engine.monitoring.batch',
        'engine.monitoring.scheduler',
        'engine.memory',
        'engine.update_check',
        'engine.logging_setup',
        'logging.handlers',
        'urllib.request',
        'webapp.routes.codebase_routes',
        'webapp.routes.proof_routes',
        'webapp.routes.evidence_routes',
        'webapp.routes.ops_routes',
        'webapp.routes.diagnostics_routes',
        'webapp.services.batch_service',
        'webapp.extensions',
        'webapp.models',
        'webapp.services.analysis_runner',
        'webapp.services.model_loader',
        'webapp.services.email_service',
        'webapp.services.monitoring_service',
        'webapp.services.alert_engine',
        'webapp.routes.phase4_routes',
        'webapp.routes.chatbot_routes',
        'webapp.routes.monitoring_routes',
        'webapp.routes.auth_routes',
        'webapp.routes.main_routes',
        'webapp.routes.admin_routes',
        'engine.modules.drift_engine',
        'engine.modules.calibration_engine',
        'engine.modules.fairness_engine',
        'engine.modules.leakage_engine',
        'engine.modules.label_noise_engine',
        'engine.modules.missing_data_engine',
        'engine.modules.root_cause_engine',
        'engine.modules.slicer_engine',
        'engine.modules.prediction_drift_engine',
        'engine.modules.temporal_analysis_engine',
        'engine.modules.threshold_simulator_engine',
        'engine.modules.error_taxonomy_engine',
        'engine.modules.model_comparison_engine',
        'engine.modules.evaluator',
        'engine.modules.validator',
        'engine.modules.capability_detector',
        'engine.modules.evidence_registry',
        'engine.modules.investigation',
        'engine.modules.ai_investigator',
        'sqlalchemy',
        'sqlalchemy.dialects.sqlite',
        'flask_sqlalchemy',
        'flask_login',
        'flask_bcrypt',
        'flask_migrate',
        'alembic',
        'pandas',
        'pandas._libs',
        'pandas._libs.tslibs',
        'numpy',
        'numpy._core',
        'numpy._core._exceptions',
        'numpy._core._dtype',
        'numpy._core._dtype_ctypes',
        'numpy._core._multiarray_umath',
        'numpy._core._multiarray_tests',
        'numpy._core._methods',
        'numpy._core._internal',
        'numpy._core._ufunc_config',
        'numpy._core._string',
        'numpy._core._rational_tests',
        'numpy.core',
        'numpy.core._multiarray_umath',
        'numpy.core._multiarray_tests',
        'numpy.linalg',
        'numpy.linalg._umath_linalg',
        'numpy.random',
        'numpy.random._common',
        'numpy.random._bounded_integers',
        'numpy.random._mt19937',
        'numpy.random._philox',
        'numpy.random._pcg64',
        'numpy.random._sfc64',
        'numpy.fft',
        'numpy.fft._pocketfft_internal',
        'numpy.polynomial',
        'scipy',
        'scipy._cyutility',
        'scipy.linalg',
        'scipy.linalg._fblas',
        'scipy.linalg._flapack',
        'scipy.sparse',
        'scipy.sparse.csgraph',
        'scipy.special',
        'scipy.special._ufuncs_cxx',
        'scipy.stats',
        'sklearn',
        'sklearn.utils',
        'sklearn.utils._cython_blas',
        'sklearn.utils._joblib',
        'sklearn.linear_model',
        'sklearn.ensemble',
        'sklearn.tree',
        'sklearn.metrics',
        # Imported only by engine/ and scratch/ code, which is bundled as data
        'sklearn.cluster',
        'sklearn.datasets',
        'sklearn.decomposition',
        'sklearn.feature_selection',
        'sklearn.inspection',
        'sklearn.model_selection',
        'sklearn.neighbors',
        'sklearn.preprocessing',
        'statsmodels.api',
        'statsmodels.formula.api',
        'statsmodels.stats.outliers_influence',
        'statsmodels.imputation.mice',
        'networkx',
        'copy',
        'itertools',
        'statistics',
        'importlib.util',
        'plotly',
        'plotly.graph_objects',
        'plotly.express',
        'plotly.io',
        'joblib',
        'shap',
        'shap._explanation',
        'cleanlab',
        'cleanlab.filter',
        'pywebview',
        'webview',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Exclude test-related modules
        'pytest',
        'tests',
        # Exclude development tools
        'sphinx',
        'black',
        'flake8',
        # Exclude unnecessary database drivers
        'psycopg2',
        'pymysql',
        'cx_Oracle',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='FeynML',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # Disable UPX to reduce false positives
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,  # Show console for debugging
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)
