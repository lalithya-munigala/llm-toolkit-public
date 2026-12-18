import os

from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"
MAX_SECONDS = 60
MAX_BYTES = 2_000_000

PROMPT = (
    "Transcribe this voice message exactly as spoken. Reply with only the transcript, "
    "with no quotes and no comments. If there is no speech, reply with exactly: NO_SPEECH"
)

_client = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    return _client


def transcribe(audio: bytes, mime_type: str = "audio/ogg") -> str:
    """Return what was said in a voice message, or an empty string if there was no speech."""
    response = _get_client().models.generate_content(
        model=MODEL,
        contents=[types.Part.from_bytes(data=audio, mime_type=mime_type), PROMPT],
    )
    text = (response.text or "").strip()
    return "" if text == "NO_SPEECH" else text