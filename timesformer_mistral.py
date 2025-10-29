import cv2
import torch
import time
import numpy as np
from transformers import AutoImageProcessor, TimesformerModel

# --- Load model ---
video_proc = AutoImageProcessor.from_pretrained("facebook/timesformer-base-finetuned-k400")
video_model = TimesformerModel.from_pretrained("facebook/timesformer-base-finetuned-k400")

# --- Capture frames ---
cap = cv2.VideoCapture(0)
frames = []
print("Capturing frames... Press 'q' to stop early.")

start_time = time.time()
while time.time() - start_time < 5:  # record for 5 seconds
    ret, frame = cap.read()
    if not ret:
        continue
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (224, 224))
    frames.append(frame_resized)
    cv2.imshow("Video Capture", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()

print(f"Captured {len(frames)} frames.")

# --- Process through TimeSformer ---
# --- Downsample frames to 8 evenly spaced ones ---
if len(frames) > 8:
    step = len(frames) // 8
    frames = [frames[i] for i in range(0, len(frames), step)][:8]

inputs = video_proc(frames, return_tensors="pt")

with torch.no_grad():
    outputs = video_model(**inputs)

# --- Convert sequence tokens to a single video embedding ---
# outputs.last_hidden_state shape: [1, sequence_length, hidden_dim]
video_embedding = outputs.last_hidden_state.mean(dim=1)  # average over tokens -> shape [1, hidden_dim]

# --- Save embedding for later use ---
embedding_vector = video_embedding[0].cpu().numpy().tolist()
print("Stored embedding for later use. Length:", len(embedding_vector))
# --- Prepare short version of embedding for text prompt ---
embed_str = ", ".join([f"{x:.3f}" for x in embedding_vector[:32]])
prompt = (
    f"Scene embedding: [{embed_str}] "
    "describe the pose of the person in 4 words"
)

print("\n Generated LLM prompt:\n", prompt)
import requests, json, time

OLLAMA_MODEL = "mistral"

print("\n Sending to Ollama...")
t0 = time.time()
try:
    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
        timeout=60
    )
    out = json.loads(resp.text)
    dt = time.time() - t0
    print(f" LLM response ({dt:.2f}s):", out.get("response", out))
except Exception as e:
    print(" LLM request failed:", e)


print("Video embedding shape:", video_embedding.shape)
print("Sample values (first 8):", [float(x) for x in video_embedding[0, :8]])

