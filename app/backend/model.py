import torch
from pathlib import Path

from transformers import (
    WhisperForConditionalGeneration,
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "models" / "whisper-finetuned"

if not MODEL_DIR.exists():
    raise RuntimeError(f"Model directory not found: {MODEL_DIR}")

print(f"Loading Whisper model from: {MODEL_DIR}")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

feature_extractor = WhisperFeatureExtractor.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)

tokenizer = WhisperTokenizer.from_pretrained(
    MODEL_DIR,
    language="ru",
    task="transcribe",
    local_files_only=True
)

processor = WhisperProcessor(
    feature_extractor=feature_extractor,
    tokenizer=tokenizer
)

model = WhisperForConditionalGeneration.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    local_files_only=True
)

model.config.forced_decoder_ids = None
model.config.suppress_tokens = []

model.to(DEVICE)
model.eval()

print("Whisper loaded successfully")


@torch.no_grad()
def transcribe(audio):
    inputs = processor(
        audio,
        sampling_rate=16000,
        return_tensors="pt"
    )

    input_features = inputs.input_features.to(
        DEVICE,
        dtype=model.dtype  # 🔥 ВАЖНО
    )

    forced_ids = processor.get_decoder_prompt_ids(
        language="ru",
        task="transcribe"
    )

    generated_ids = model.generate(
        input_features,
        forced_decoder_ids=forced_ids,
        max_length=225
    )

    text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]

    return text.lower()
