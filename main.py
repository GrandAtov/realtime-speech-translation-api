from fastapi import FastAPI, UploadFile, File
from transformers import pipeline
import os
import uuid

app = FastAPI()

# ASR
asr = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-small",
    device=0,
    chunk_length_s=15,
    generate_kwargs={"language": "id"}
)

# Translator (M2M100 dengan src_lang & tgt_lang)
translator = pipeline(
    "translation",
    model="facebook/m2m100_418M",
    src_lang="id",
    tgt_lang="en",
    device=0
)
def split_text(text, max_length=300):
    words = text.split()
    return [" ".join(words[i:i+max_length]) for i in range(0, len(words), max_length)]

@app.post("/process")
async def process(file: UploadFile = File(...)):
    filename = f"temp_{uuid.uuid4()}.mp3"

    with open(filename, "wb") as f:
        f.write(await file.read())

    text = asr(filename)["text"]

    translated = translator(text, max_new_tokens=100)[0]["translation_text"]

    os.remove(filename)

    return {"text": text, "translation": translated}
