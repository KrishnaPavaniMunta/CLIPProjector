from flask import Flask, render_template, Response, send_from_directory
import cv2
import onnxruntime as ort
from transformers import CLIPImageProcessor
import numpy as np
import requests, json, time
from threading import Thread, Lock
from queue import Queue
import base64

app = Flask(__name__)

# ========== CONFIG ==========
MODEL_PATH = "clip_projector_fused_v11.onnx"
OLLAMA_MODEL = "mistral"
FRAME_INTERVAL = 2.0

# Initialize models and processors
sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")

# Shared state
latest_embedding = None
latest_frame = None
latest_response = None
response_queue = Queue(maxsize=10)  # Keep last 10 responses
lock = Lock()
running = True

def vision_thread():
    global latest_embedding, latest_frame
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No camera found.")
    print("Camera started..")

    while running:
        ret, frame = cap.read()
        if not ret:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = proc(images=frame_rgb, return_tensors="np")["pixel_values"]
        emb = sess.run(None, {"pixel_values": inputs})[0].flatten()

        # Update latest embedding and frame
        with lock:
            latest_embedding = emb
            latest_frame = frame

        time.sleep(0.033)  # ~30 FPS

    cap.release()

def reasoning_thread():
    global latest_embedding, latest_response
    while running:
        time.sleep(FRAME_INTERVAL)
        with lock:
            if latest_embedding is None:
                continue
            emb = latest_embedding.copy()

        # Convert to text snippet
        embed_str = ", ".join([f"{x:.3f}" for x in emb[:32]])
        prompt = f"Scene embedding: [{embed_str}] Check the input frame and respond only if anything dangerous otherwise say its safe. Describe in detail in just 4 words."

        t0 = time.time()
        try:
            resp = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
                timeout=60
            )
            out = json.loads(resp.text)
            dt = time.time() - t0
            response = {
                'text': out.get('response', 'No response'),
                'time': time.strftime('%H:%M:%S'),
                'latency': f"{dt:.2f}s"
            }
            response_queue.put(response)
            latest_response = response
        except Exception as e:
            print("LLM request failed:", e)

def gen_frames():
    while True:
        with lock:
            if latest_frame is None:
                continue
            frame = latest_frame.copy()

        # Add latest response as overlay
        if latest_response:
            text = f"{latest_response['text']} ({latest_response['latency']})"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stream')
def stream():
    def event_stream():
        while True:
            if not response_queue.empty():
                response = response_queue.get()
                yield f"data: {json.dumps(response)}\n\n"
            time.sleep(0.1)
    return Response(event_stream(), mimetype="text/event-stream")

if __name__ == '__main__':
    # Create and start threads
    vt = Thread(target=vision_thread)
    rt = Thread(target=reasoning_thread)
    vt.start()
    rt.start()

    try:
        app.run(host='0.0.0.0', port=5000, threaded=True)
    except KeyboardInterrupt:
        running = False
        vt.join()
        rt.join()