from transformers import AutoImageProcessor, TimesformerModel
import torch

print("Loading TimeSformer...")
video_proc = AutoImageProcessor.from_pretrained("facebook/timesformer-base-finetuned-k400")
video_model = TimesformerModel.from_pretrained("facebook/timesformer-base-finetuned-k400")

dummy = torch.randn(1, 8, 3, 224, 224)
with torch.no_grad():
    out = video_model(dummy)

print("TimeSformer loaded successfully! Output shape:", out.last_hidden_state.shape)
