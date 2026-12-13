"""
FeynML Desktop - Path Resolution
================================
Handles resource path resolution for both development and frozen (PyInstaller) environments.
"""

import os
import sys
from pathlib import Path


def get_root_dir():
    """
    Get the application root directory.
    
    In development: project root directory
    In frozen: PyInstaller _MEIPASS or executable directory
    """
    if getattr(sys, 'frozen', False):
        # Running as PyInstaller bundle
        if hasattr(sys, '_MEIPASS'):
            # PyInstaller temp extraction directory
            return Path(sys._MEIPASS)
        else:
            # Executable directory
            return Path(sys.executable).parent
    else:
        # Development mode
        return Path(__file__).parent.parent


def get_data_dir():
    """
    Get the writable application data directory.
    
    Uses %LOCALAPPDATA%\FeynML on Windows.
    This is where user data, database, uploads, and reports are stored.
    """
    if sys.platform == 'win32':
        # Windows: %LOCALAPPDATA%\FeynML
        local_appdata = os.environ.get('LOCALAPPDATA', os.path.expanduser('~\\AppData\\Local'))
        data_dir = Path(local_appdata) / 'FeynML'
    else:
        # Fallback for other platforms
        data_dir = Path.home() / '.feynml'
    
    # Create directory if it doesn't exist
    data_dir.mkdir(parents=True, exist_ok=True)
    
    return data_dir


def get_database_path():
    """Get the SQLite database path in the writable data directory."""
    data_dir = get_data_dir()
    return str(data_dir / 'feynml.db')


def get_uploads_dir():
    """Get the uploads directory in the writable data directory."""
    data_dir = get_data_dir()
    uploads_dir = data_dir / 'uploads'
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return str(uploads_dir)


def get_reports_dir():
    """Get the reports directory in the writable data directory."""
    data_dir = get_data_dir()
    reports_dir = data_dir / 'reports'
    reports_dir.mkdir(parents=True, exist_ok=True)
    return str(reports_dir)


def get_logs_dir():
    """Get the logs directory in the writable data directory."""
    data_dir = get_data_dir()
    logs_dir = data_dir / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    return str(logs_dir)


def get_temp_dir():
    """Get the temp directory in the writable data directory."""
    data_dir = get_data_dir()
    temp_dir = data_dir / 'temp'
    temp_dir.mkdir(parents=True, exist_ok=True)
    return str(temp_dir)


def get_engine_dir():
    """Get the engine modules directory (bundled resources)."""
    root_dir = get_root_dir()
    return str(root_dir / 'engine')


def get_webapp_dir():
    """Get the webapp directory (bundled resources)."""
    root_dir = get_root_dir()
    return str(root_dir / 'webapp')


def get_templates_dir():
    """Get the templates directory (bundled resources)."""
    webapp_dir = get_webapp_dir()
    return str(Path(webapp_dir) / 'templates')


def get_static_dir():
    """Get the static directory (bundled resources)."""
    webapp_dir = get_webapp_dir()
    return str(Path(webapp_dir) / 'static')


def get_config_path():
    """Get the config file path in the writable data directory."""
    data_dir = get_data_dir()
    return str(data_dir / 'config.json')


def is_frozen():
    """Check if running as a frozen PyInstaller executable."""
    return getattr(sys, 'frozen', False)


def get_resource_path(relative_path):
    """
    Get absolute path to a resource, handling PyInstaller bundling.
    
    Args:
        relative_path: Relative path from root directory (e.g., 'webapp/templates/index.html')
    
    Returns:
        Absolute path to the resource
    """
    root_dir = get_root_dir()
    return str(root_dir / relative_path)


def ensure_directories():
    """Ensure all required directories exist."""
    get_data_dir()
    get_uploads_dir()
    get_reports_dir()
    get_logs_dir()
    get_temp_dir()


if __name__ == '__main__':
    # Test path resolution
    print("=" * 60)
    print("FeynML Path Resolution Test")
    print("=" * 60)
    print(f"Frozen: {is_frozen()}")
    print(f"Root Dir: {get_root_dir()}")
    print(f"Data Dir: {get_data_dir()}")
    print(f"Database: {get_database_path()}")
    print(f"Uploads: {get_uploads_dir()}")
    print(f"Reports: {get_reports_dir()}")
    print(f"Logs: {get_logs_dir()}")
    print(f"Temp: {get_temp_dir()}")
    print(f"Engine: {get_engine_dir()}")
    print(f"Webapp: {get_webapp_dir()}")
    print(f"Templates: {get_templates_dir()}")
    print(f"Static: {get_static_dir()}")
    print("=" * 60)
