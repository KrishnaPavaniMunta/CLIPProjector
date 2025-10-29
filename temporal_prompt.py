from transformers import TimesformerModel, VideoMAEImageProcessor
import torch
import onnxruntime as ort
from transformers import CLIPImageProcessor
import numpy as np
import cv2, requests, json, time
from threading import Thread, Lock

# ========== CONFIG ==========
MODEL_PATH = "clip_projector_fused_v11.onnx"
OLLAMA_MODEL = "mistral"  
FRAME_INTERVAL = 2.0     

sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")

# ====== TimeSformer (for motion understanding) ======
video_processor = VideoMAEImageProcessor.from_pretrained("facebook/timesformer-base-finetuned-k400")
video_model = TimesformerModel.from_pretrained("facebook/timesformer-base-finetuned-k400")
print("TimeSformer loaded successfully!")


# ---- Quick sanity test for TimeSformer ----
dummy_video = torch.randn(1, 3, 8, 224, 224)  # (batch, channels, frames, height, width)
with torch.no_grad():
    outputs = video_model(dummy_video)
print("TimeSformer test output shape:", outputs.last_hidden_state.shape)


latest_embedding = None
lock = Lock()
running = True

def vision_thread():
    global latest_embedding
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No camera found.")
    print("Camera started..")
    frames = []  # store frames for video snippet
    while running:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(cv2.resize(frame, (224, 224)))

        inputs = proc(images=frame, return_tensors="np")["pixel_values"]
        if len(frames) >= 8:  # process every 8 frames as one clip
            video = np.stack(frames, axis=0)
            video_tensor = torch.tensor(video).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0  # (1,3,8,224,224)
            
            with torch.no_grad():
                outputs = video_model(video_tensor)
            video_emb = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
            print(f"Video embedding shape: {video_emb.shape}")

            frames = []  # clear for next batch

        emb = sess.run(None, {"pixel_values": inputs})[0].flatten()

        # Update latest embedding
        with lock:
            latest_embedding = emb

        cv2.imshow("Live Feed", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# --- Reasoning thread: periodic LLM calls ---
def reasoning_thread():
    global latest_embedding
    while running:
        time.sleep(FRAME_INTERVAL)
        with lock:  
            if latest_embedding is None:
                continue
            emb = latest_embedding.copy()

        # Convert to text snippet
        embed_str = ", ".join([f"{x:.3f}" for x in emb[:32]])
        prompt = f"Scene embedding: [{embed_str}] Check the input frame and repond only if anything dangerous otehr wise say its safe . Descibe in detail. in just 4 words."

        t0 = time.time()
        try:
            resp = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
                timeout=60
            )
            out = json.loads(resp.text)
            dt = time.time() - t0
            print(f"\nLLM response ({dt:.2f}s): {out.get('response', out)}\n")
        except Exception as e:
            print(" LLM request failed:", e)

# --- Start threads ---
vt = Thread(target=vision_thread)
rt = Thread(target=reasoning_thread)
vt.start()
rt.start()

try:
    vt.join()
except KeyboardInterrupt:
    running = False
    vt.join()
    rt.join()
