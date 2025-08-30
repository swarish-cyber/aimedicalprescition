import torch
import torchaudio
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
from huggingface_hub import hf_hub_download

# Device setup: use GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"

# Initialize model and processor for speech-to-text
model_name = "ibm-granite/granite-speech-3.3-2b"
processor = AutoProcessor.from_pretrained(model_name)
tokenizer = processor.tokenizer
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_name, device_map=device, torch_dtype=torch.bfloat16
)

# Load audio sample (mono, 16kHz) from Huggingface Hub
audio_path = hf_hub_download(repo_id=model_name, filename="10226_10111_000000.wav")
wav, sr = torchaudio.load(audio_path, normalize=True)
assert wav.shape[0] == 1 and sr == 16000

# Create chat-style prompt for transcription
system_prompt = (
    "Knowledge Cutoff Date: April 2024.\n"
    "Today's Date: April 9, 2025.\n"
    "You are Granite, developed by IBM. You are a helpful AI assistant."
)
user_prompt = "<|audio|>can you transcribe the speech into a written format?"

chat = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt},
]

prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

# Prepare inputs and run model
model_inputs = processor(prompt, wav, device=device, return_tensors="pt").to(device)
model_outputs = model.generate(**model_inputs, max_new_tokens=200, do_sample=False, num_beams=1)

# Extract generated tokens beyond input prompt tokens
num_input_tokens = model_inputs["input_ids"].shape[-1]
new_tokens = torch.unsqueeze(model_outputs[0, num_input_tokens:], dim=0)

# Decode transcription output text
output_text = tokenizer.batch_decode(new_tokens, add_special_tokens=False, skip_special_tokens=True)

print(f"STT output = {output_text[0].upper()}")
