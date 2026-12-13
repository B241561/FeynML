"""
FeynML Desktop Launcher
========================
Thin desktop launcher that starts the Flask application locally and presents it in a desktop window.
"""

import os
import sys
import time
import socket
import subprocess
import webbrowser
from pathlib import Path

# Add project root to path for imports
if getattr(sys, 'frozen', False):
    # Running as PyInstaller bundle
    root_dir = Path(sys._MEIPASS)
else:
    # Development mode
    root_dir = Path(__file__).parent.parent

sys.path.insert(0, str(root_dir))

from desktop.paths import (
    get_data_dir,
    get_database_path,
    get_uploads_dir,
    get_reports_dir,
    get_logs_dir,
    get_temp_dir,
    ensure_directories,
    is_frozen
)


def find_available_port(start_port=5000, max_attempts=10):
    """
    Find an available localhost port.
    
    Args:
        start_port: Starting port to check
        max_attempts: Maximum number of ports to try
    
    Returns:
        Available port number or None if none found
    """
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('127.0.0.1', port))
                return port
            except OSError:
                continue
    return None


def check_server_ready(host, port, timeout=30, interval=0.5):
    """
    Check if the Flask server is ready by attempting to connect.
    
    Args:
        host: Server host
        port: Server port
        timeout: Maximum time to wait in seconds
        interval: Check interval in seconds
    
    Returns:
        True if server is ready, False otherwise
    """
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(1)
                result = s.connect_ex((host, port))
                if result == 0:
                    return True
        except:
            pass
        time.sleep(interval)
    
    return False


def start_flask_app(port, host='127.0.0.1'):
    """
    Start the Flask application as a subprocess.
    
    Args:
        port: Port to bind to
        host: Host to bind to
    
    Returns:
        Subprocess object
    """
    # Set environment variables for Flask configuration
    env = os.environ.copy()
    env['FLASK_APP'] = 'webapp.app'
    env['FLASK_ENV'] = 'production'
    env['DATABASE_URL'] = f'sqlite:///{get_database_path()}'
    env['UPLOAD_FOLDER'] = get_uploads_dir()
    env['REPORT_FOLDER'] = get_reports_dir()
    env['LOG_FILE'] = os.path.join(get_logs_dir(), 'app.log')
    
    # Ensure directories exist
    ensure_directories()
    
    # Import and run Flask app directly (no subprocess for better control)
    from webapp.app import app
    
    # Configure app for desktop mode
    app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{get_database_path()}'
    app.config['UPLOAD_FOLDER'] = get_uploads_dir()
    
    # Run Flask in a separate thread
    from threading import Thread
    
    def run_flask():
        app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)
    
    flask_thread = Thread(target=run_flask, daemon=True)
    flask_thread.start()
    
    return flask_thread


def launch_browser(host, port):
    """
    Launch the default web browser to the FeynML application.
    
    Args:
        host: Server host
        port: Server port
    """
    url = f'http://{host}:{port}'
    webbrowser.open(url)


def main():
    """Main entry point for the desktop launcher."""
    print("=" * 60)
    print("FeynML Desktop Launcher")
    print("=" * 60)
    
    # Ensure directories存在
    ensure_directories()
    
    print(f"Data directory: {get_data_dir()}")
    print(f"Database: {get_database_path()}")
    print(f"Uploads: {get_uploads_dir()}")
    print(f"Reports: {get_reports_dir()}")
    print(f"Logs: {get_logs_dir()}")
    print(f"Temp: {get_temp_dir()}")
    
    # Find available port
    port = find_available_port(5000, 50)
    if not port:
        print("ERROR: No available port found")
        sys.exit(1)
    
    print(f"Starting Flask server on port {port}...")
    
    # Start Flask app
    flask_thread = start_flask_app(port, '127.0.0.1')
    
    # Wait for server to be ready
    print("Waiting for server to start...")
    if not check_server_ready('127.0.0.1', port, timeout=30):
        print("ERROR: Server failed to start within timeout")
        sys.exit(1)
    
    print(f"Server ready at http://127.0.0.1:{port}")
    
    # Launch browser
    print("Launching browser...")
    launch_browser('127.0.0.1', port)
    
    print("=" * 60)
    print("FeynML is running")
    print("Press Ctrl+C to stop")
    print("=" * 60)
    
    # Keep main thread alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down...")
        sys.exit(0)


if __name__ == '__main__':
    main()
