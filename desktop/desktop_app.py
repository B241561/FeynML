"""
FeynML Desktop UI Shell
========================
Desktop window wrapper using pywebview to present the Flask application.
"""

import sys
import time
from pathlib import Path

# Early logging before any imports that might fail
def early_log(message):
    """Write message to log file before full initialization."""
    try:
        import os
        log_dir = os.path.join(os.environ.get('LOCALAPPDATA', '.'), 'FeynML', 'logs')
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, 'desktop_early.log')
        with open(log_file, 'a') as f:
            timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
            f.write(f"[{timestamp}] {message}\n")
    except Exception as e:
        # If logging fails, try to print to stderr
        try:
            import sys
            print(f"EARLY LOG ERROR: {e}", file=sys.stderr)
            print(f"EARLY LOG MESSAGE: {message}", file=sys.stderr)
        except:
            pass

early_log("=== FeynML Desktop Early Startup ===")
early_log(f"Python version: {sys.version}")
early_log(f"Frozen: {getattr(sys, 'frozen', False)}")
early_log(f"Executable: {getattr(sys, 'executable', 'N/A')}")

import webview
import threading
import atexit
import signal
import socket
import urllib.request
import urllib.error

early_log("Basic imports successful")

# Add project root to path for imports (critical for PyInstaller frozen mode)
if getattr(sys, 'frozen', False):
    # Running as PyInstaller bundle
    root_dir = Path(sys._MEIPASS)
    early_log(f"sys._MEIPASS: {sys._MEIPASS}")
else:
    # Development mode
    root_dir = Path(__file__).parent.parent
    early_log(f"Development mode root: {root_dir}")

sys.path.insert(0, str(root_dir))
early_log(f"Added to sys.path: {root_dir}")

from desktop.paths import get_data_dir, ensure_directories, get_logs_dir

early_log("desktop.paths imported successfully")


def log_message(message):
    """Write message to log file for debugging."""
    try:
        logs_dir = get_logs_dir()
        log_file = Path(logs_dir) / 'desktop_startup.log'
        with open(log_file, 'a') as f:
            timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
            f.write(f"[{timestamp}] {message}\n")
    except:
        pass


class FeynMLDesktopApp:
    """Desktop application wrapper for FeynML."""
    
    def __init__(self, host='127.0.0.1', port=5000):
        self.host = host
        self.port = port
        self.window = None
        self.flask_thread = None
        self.flask_app = None
        self.shutdown_requested = False
        
        # Register cleanup on exit
        atexit.register(self.cleanup)
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
    
    def signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        print(f"\nReceived signal {signum}, shutting down...")
        self.shutdown_requested = True
        self.cleanup()
        sys.exit(0)
    
    def cleanup(self):
        """Clean up resources on shutdown."""
        if self.shutdown_requested:
            return
        
        self.shutdown_requested = True
        
        print("Cleaning up...")
        
        # Close webview window if open
        if self.window:
            try:
                self.window.destroy()
            except:
                pass
        
        print("Cleanup complete")
    
    def check_server_ready(self, timeout=30, interval=0.5):
        """
        Check if the Flask server is ready by making an HTTP request.
        
        Args:
            timeout: Maximum time to wait in seconds
            interval: Check interval in seconds
        
        Returns:
            True if server is ready, False otherwise
        """
        url = f'http://{self.host}:{self.port}/'
        start_time = time.time()
        
        print(f"Checking Flask readiness at {url}...")
        
        while time.time() - start_time < timeout:
            try:
                with urllib.request.urlopen(url, timeout=1) as response:
                    if response.status == 200:
                        print(f"Flask server ready (HTTP {response.status})")
                        return True
                    else:
                        print(f"Flask returned HTTP {response.status}, retrying...")
            except urllib.error.URLError:
                # Server not ready yet
                pass
            except socket.timeout:
                # Request timed out
                pass
            except Exception as e:
                print(f"Error checking server: {e}")
            
            time.sleep(interval)
        
        print(f"Flask server failed to start within {timeout}s timeout")
        return False
    
    def start_flask(self):
        """Start the Flask application in a separate thread."""
        try:
            # Import numpy before plotly to fix PyInstaller frozen environment issue
            import numpy
            log_message("Importing webapp.app...")
            print("Importing webapp.app...")
            from webapp.app import app
            log_message("webapp.app imported successfully")
            print("webapp.app imported successfully")
            
            # Configure app for desktop mode
            from desktop.paths import (
                get_database_path,
                get_uploads_dir,
                get_reports_dir,
                get_logs_dir
            )
            
            log_message(f"Database path: {get_database_path()}")
            log_message(f"Uploads dir: {get_uploads_dir()}")
            print(f"Database path: {get_database_path()}")
            print(f"Uploads dir: {get_uploads_dir()}")
            
            app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{get_database_path()}'
            app.config['UPLOAD_FOLDER'] = get_uploads_dir()
            
            # Initialize database
            log_message("Initializing database...")
            print("Initializing database...")
            with app.app_context():
                from webapp.extensions import db
                db.create_all()
            log_message("Database initialized")
            print("Database initialized")
            
            # Run Flask
            log_message(f"Starting Flask server on {self.host}:{self.port}...")
            print(f"Starting Flask server on {self.host}:{self.port}...")
            app.run(host=self.host, port=self.port, debug=False, use_reloader=False, threaded=True)
        except Exception as e:
            log_message(f"ERROR starting Flask: {e}")
            print(f"ERROR starting Flask: {e}")
            import traceback
            traceback.print_exc()
            log_message(traceback.format_exc())
    
    def start(self):
        """Start the desktop application."""
        log_message("=== FeynML Desktop Startup ===")
        log_message(f"Host: {self.host}, Port: {self.port}")
        log_message(f"Frozen: {getattr(sys, 'frozen', False)}")
        
        # Ensure directories exist
        ensure_directories()
        log_message("Directories ensured")
        
        print(f"Starting Flask server on {self.host}:{self.port}...")
        
        # Start Flask in background thread
        log_message("Starting Flask thread...")
        self.flask_thread = threading.Thread(target=self.start_flask, daemon=True)
        self.flask_thread.start()
        log_message("Flask thread started")
        
        # Wait for Flask to be ready with HTTP check
        log_message("Waiting for Flask readiness...")
        if not self.check_server_ready(timeout=30, interval=0.5):
            log_message("ERROR: Flask server failed to start")
            print("ERROR: Flask server failed to start")
            print("The application cannot continue without a running Flask server.")
            sys.exit(1)
        
        log_message(f"Flask server ready at http://{self.host}:{self.port}")
        print(f"Flask server ready at http://{self.host}:{self.port}")
        
        # Create webview window
        log_message("Starting WebView window...")
        print("Starting WebView window...")
        self.window = webview.create_window(
            title='FeynML - ML Failure Investigation Engine',
            url=f'http://{self.host}:{self.port}',
            width=1400,
            height=900,
            resizable=True,
            fullscreen=False,
            confirm_close=True,
            background_color='#FFFFFF'
        )
        
        # Start webview
        log_message("Starting pywebview...")
        webview.start(debug=False)
        log_message("pywebview exited")


def main(host='127.0.0.1', port=None):
    """Main entry point for desktop application."""
    if port is None:
        from desktop.launcher import find_available_port
        port = find_available_port(5000, 50)
        if not port:
            print("ERROR: No available port found")
            sys.exit(1)
    
    print(f"Starting FeynML Desktop on http://{host}:{port}")
    print(f"Data directory: {get_data_dir()}")
    
    app = FeynMLDesktopApp(host, port)
    app.start()


if __name__ == '__main__':
    main()
