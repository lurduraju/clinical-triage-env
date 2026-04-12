import threading
import time
import subprocess
import sys
import socket
import re

import gradio as gr
import uvicorn


from fastapi import FastAPI
from gradio.routes import mount_gradio_app
from server.app import app as fastapi_app

# -------- CHECK PORT -------- #
def is_port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("localhost", port)) == 0

BASE_URL = "http://127.0.0.1:7860/api"


# -------- RUN TRIAGE (OPTIMIZED) -------- #
def run_triage(task, seed):
    yield ("⏳ Running...", "", "", "")

    cmd = [
        sys.executable,
        "inference.py",
        "--task",
        task,
        "--seed",
        str(seed),
        "--openenv-url",
        BASE_URL,
    ]

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        logs = ""
        step_count = 0

        for line in process.stdout:
            logs += line

            if "[STEP]" in line:
                step_count += 1

            # 🔥 Stream EXACT logs (no modification)
            yield (
                f"⏳ Running... ({step_count} steps)",
                "",
                "",
                logs
            )

        process.wait()

        # Extract score
        score_match = re.search(r"score=([0-9.]+)", logs)
        score = score_match.group(1) if score_match else "N/A"

        yield (
            "✅ Completed",
            score,
            f"Total Steps: {step_count}",
            logs
        )

    except Exception as e:
        yield ("❌ Error", "", "", str(e))

# -------- UI -------- #
with gr.Blocks(title="Clinical Triage AI Dashboard", theme=gr.themes.Soft()) as demo:

    # -------- HEADER -------- #
    gr.Markdown("""
# 🏥 Clinical Triage Sequencer
### OpenEnv Reinforcement Learning | Hospital Decision Support System
""")

    # -------- MAIN LAYOUT -------- #
    with gr.Row():

        # -------- LEFT PANEL -------- #
        with gr.Column(scale=1):

            gr.Markdown("## ⚙️ Run Configuration")

            task = gr.Dropdown(
                ["easy", "medium", "hard"],
                value="easy",
                label="🧪 Task Difficulty"
            )

            seed = gr.Slider(
                0, 100, value=42, step=1,
                label="🎲 Random Seed"
            )

            run_btn = gr.Button("▶ Run Simulation", variant="primary")

            gr.Markdown("## 📊 Task Overview")
            gr.Markdown("""
- **Easy** → Stable triage, basic prioritization  
- **Medium** → Noisy signals, uncertain patients  
- **Hard** → High-risk, dynamic emergency conditions  
""")

        # -------- RIGHT PANEL -------- #
        with gr.Column(scale=2):

            gr.Markdown("## 📡 Simulation Results")

            with gr.Row():
                status = gr.Textbox(label="✅ Status")
                score = gr.Textbox(label="🏆 Final Score")
                summary = gr.Textbox(label="📈 Summary")

            gr.Markdown("## 📜 Full Episode Log")

            logs = gr.Code(
                label="Raw Output (inference.py)",
                language="python",
                lines=20
            )

    # -------- BUTTON ACTION -------- #
    run_btn.click(
        fn=run_triage,
        inputs=[task, seed],
        outputs=[status, score, summary, logs],
    )

app = FastAPI()

# mount OpenEnv API (this gives /reset, /step, /state)
app.mount("/api", fastapi_app)

# mount Gradio UI
app = mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)