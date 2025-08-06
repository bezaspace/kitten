from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel
import tempfile
import os

try:
    from kittentts import KittenTTS
    import soundfile as sf
except ImportError:
    KittenTTS = None
    sf = None

app = FastAPI()

# Load the model at startup
model = None
@app.on_event("startup")
def load_model():
    global model
    if KittenTTS:
        model = KittenTTS("KittenML/kitten-tts-nano-0.1")

class SynthesizeRequest(BaseModel):
    text: str
    voice: str = Query("expr-voice-2-f", description="Voice name")

@app.post("/synthesize")
def synthesize(req: SynthesizeRequest):
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    if not req.text or len(req.text) > 500:
        raise HTTPException(status_code=400, detail="Text must be 1-500 characters.")
    try:
        audio = model.generate(req.text, voice=req.voice)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            sf.write(tmp.name, audio, 24000)
            tmp_path = tmp.name
        return FileResponse(tmp_path, media_type="audio/wav", filename="output.wav")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def root():
    return {"message": "KittenTTS API is running. POST to /synthesize with text and voice."}
