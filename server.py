import os
import sys

# Change working directory and sys.path to inner 'water' folder if present
current_dir = os.path.dirname(os.path.abspath(__file__))
water_dir = os.path.join(current_dir, "water")

if os.path.isdir(water_dir) and os.path.exists(os.path.join(water_dir, "server.py")):
    os.chdir(water_dir)
    sys.path.insert(0, water_dir)

if __name__ == "__main__":
    import uvicorn
    import webbrowser
    import threading
    import time

    def open_browser():
        time.sleep(1.0)
        webbrowser.open("http://127.0.0.1:8000")

    threading.Thread(target=open_browser, daemon=True).start()
    print("=======================================================")
    print(" Starting Water Quality AI Agent Web Server...")
    print(" Dashboard URL: http://127.0.0.1:8000 or http://localhost:8000")
    print("=======================================================")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
