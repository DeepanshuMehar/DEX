import subprocess
import sys
import time
import threading
import webview


URL = "http://127.0.0.1:8000"
LOADING_TIME = 35.0


LOADING_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">

<style>
    * {
        box-sizing: border-box;
    }

    body {
        margin: 0;
        width: 100vw;
        height: 100vh;

        background: rgb(5, 5, 16);
        color: white;

        display: flex;
        align-items: center;
        justify-content: center;

        font-family: Arial, sans-serif;
        overflow: hidden;
    }

    .container {
        width: 320px;
        text-align: center;
    }

    .logo {
        font-size: 42px;
        font-weight: 700;
        letter-spacing: 7px;
        margin-bottom: 14px;
    }

    .status {
        color: rgb(150, 150, 160);
        font-size: 14px;
        min-width: 300px;
        margin-bottom: 22px;
    }

    .progress-container {
        width: 100%;
        height: 4px;

        background: rgb(30, 30, 42);
        border-radius: 10px;
        overflow: hidden;
    }

    .progress-bar {
        width: 0%;
        height: 100%;

        background: rgb(255, 255, 255);
        border-radius: 10px;

        transition: width 0.1s linear;
    }
</style>

<script>
function updateStatus(text) {
    document.getElementById("status").innerText = text;
}

function updateProgress(percent) {
    document.getElementById("progress").style.width = percent + "%";
}
</script>

</head>

<body>

<div class="container">

    <div class="logo">DEX</div>

    <div class="status" id="status">
        Starting DEX...
    </div>

    <div class="progress-container">
        <div class="progress-bar" id="progress"></div>
    </div>

</div>

</body>
</html>
"""


def start_server():
    return subprocess.Popen(
        [sys.executable, "run.py"]
    )


server = start_server()

window = webview.create_window(
    "DEX",
    html=LOADING_HTML,
    width=1280,
    height=800,
    resizable=True
)


def update_status(text):
    window.evaluate_js(
        f"updateStatus({text!r});"
    )


def update_progress(percent):
    window.evaluate_js(
        f"updateProgress({percent:.2f});"
    )


def loading_screen():

    stages = [
        (0, "Starting DEX..."),
        (2.5, "Starting local server..."),
        (5, "Loading Groq..."),
        (7.5, "Loading local LLM..."),
        (10, "Initializing AI modules..."),
        (12.5, "Integrating voice model..."),
        (15, "Initializing speech recognition..."),
        (17.5, "Loading image generation..."),
        (20, "Loading system tools..."),
        (22.5, "Connecting DEX modules..."),
        (25, "DEX ready.")
    ]

    start_time = time.perf_counter()

    while True:

        elapsed = time.perf_counter() - start_time

        percent = min(
            (elapsed / LOADING_TIME) * 100,
            100
        )

        update_progress(percent)

        for i in range(len(stages) - 1):
            if stages[i][0] <= elapsed < stages[i + 1][0]:
                update_status(stages[i][1])
                break

        if elapsed >= LOADING_TIME:
            break

        time.sleep(0.05)

    update_progress(100)
    update_status("DEX ready.")

    time.sleep(0.3)

    window.load_url(URL)


threading.Thread(
    target=loading_screen,
    daemon=True
).start()


try:
    webview.start()

finally:
    server.terminate()
    server.wait()