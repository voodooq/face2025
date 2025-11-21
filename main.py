import multiprocessing
import time
import requests
import webview
import sys
import subprocess
import os

STATUS_FILE = 'splash_status.txt'

def start_flask_server_process():
    import run_server
    run_server.start_server()

class Api:
    def __init__(self, server_process):
        self._server_process = server_process

    def shutdown(self):
        print("Shutdown requested from JS.")
        # Get the window object dynamically
        if webview.windows:
            webview.windows[0].destroy()
        
        if self._server_process and self._server_process.is_alive():
            self._server_process.terminate()
            self._server_process.join()
        sys.exit(0)

if __name__ == '__main__':
    multiprocessing.freeze_support() # Needed for PyInstaller

    # Create status file for splash screen
    with open(STATUS_FILE, 'w', encoding='utf-8') as f:
        f.write("正在初始化...")

    # Start the splash screen in a separate process
    splash_process = subprocess.Popen([sys.executable, 'splash_screen.py'])

    # Start the Flask server in a separate process
    server_process = multiprocessing.Process(target=start_flask_server_process, daemon=True)
    server_process.start()

    with open(STATUS_FILE, 'w', encoding='utf-8') as f:
        f.write("正在启动服务器...")

    # Wait for the Flask server to be ready by checking its health endpoint
    server_ready = False
    try:
        # Wait for a maximum of 30 seconds for the server to start
        for i in range(30):
            try:
                response = requests.get('http://127.0.0.1:5000/health')
                if response.status_code == 200:
                    server_ready = True
                    with open(STATUS_FILE, 'w', encoding='utf-8') as f:
                        f.write("服务器已启动，正在加载界面...")
                    break
                else:
                    with open(STATUS_FILE, 'w', encoding='utf-8') as f:
                        f.write(f"等待服务器响应... (状态码: {response.status_code})")
                    time.sleep(1)
            except requests.exceptions.ConnectionError:
                with open(STATUS_FILE, 'w', encoding='utf-8') as f:
                    f.write("等待服务器响应... (连接中)")
                time.sleep(1)
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        # Terminate the splash screen process
        splash_process.terminate()
        splash_process.wait()
        if os.path.exists(STATUS_FILE):
            os.remove(STATUS_FILE)

    if server_ready:
        # Create the main window
        api = Api(server_process)
        window = webview.create_window(
            '人脸识别应用',
            'http://127.0.0.1:5000',
            fullscreen=True,
            js_api=api
        )
        webview.start(debug=False)
        
        # Ensure server process is terminated on exit
        if server_process.is_alive():
            server_process.terminate()
            server_process.join()
    else:
        print("Failed to start the server. Exiting.")
        if server_process.is_alive():
            server_process.terminate()
            server_process.join()
        sys.exit(1)