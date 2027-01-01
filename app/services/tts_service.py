import io
import time
import logging
from pathlib import Path
from typing import Union, Optional
import soundfile as sf
from config import TTS_DEFAULT_VOICE, TTS_SAMPLE_RATE, TTS_MODEL_PATH, TTS_SPEED

logger = logging.getLogger(__name__)

class TTS_Service:
    def __init__(
        self,
        model_path: Union[str, Path] = None,
        voices_path: Union[str, Path] = None,
        voice_id: str = None
    ):
        self.model_path = Path(model_path) if model_path else Path(TTS_MODEL_PATH)
        if voices_path:
            self.voices_path = Path(voices_path)
        else:
            self.voices_path = self.model_path.parent / "voices.bin"
        self.default_voice = voice_id or TTS_DEFAULT_VOICE
        self.kokoro = None
        self.init_model()

    def init_model(self):
        try:
            from kokoro_onnx import Kokoro
            if self.model_path.exists() and self.voices_path.exists():
                self.kokoro = Kokoro(str(self.model_path), str(self.voices_path))
                logger.info(f"[TTS] Kokoro-ONNX initialized successfully from {self.model_path}")
                # Warmup inference to trigger graph compilation & phonemizer load during server startup
                start_w = time.time()
                _ = self.kokoro.create("warmup", voice=self.default_voice, speed=1.0, lang="en-us")
                logger.info(f"[TTS] Kokoro-ONNX warmed up in {int((time.time() - start_w) * 1000)} ms")
            else:
                logger.error(f"[TTS] Model or voices file missing: {self.model_path}, {self.voices_path}")
        except Exception as e:
            logger.error(f"[TTS] Failed to initialize Kokoro-ONNX: {e}")

    def synthesize(self, text: str, voice: Optional[str] = None, speed: float = TTS_SPEED) -> bytes:
        if not self.kokoro:
            raise RuntimeError("Kokoro TTS model is not initialized")
        
        start_time = time.time()
        voice_to_use = voice or self.default_voice
        
        samples, sample_rate = self.kokoro.create(text, voice=voice_to_use, speed=speed, lang="en-us")
        
        buffer = io.BytesIO()
        sf.write(buffer, samples, sample_rate, format='WAV')
        wav_bytes = buffer.getvalue()
        
        elapsed_ms = int((time.time() - start_time) * 1000)
        logger.info(f"[TTS] Generated speech in {elapsed_ms} ms")
        return wav_bytes

    def generate(
        self,
        text: str,
        output_path: Union[str, Path],
        voice: Optional[str] = None,
        speed: float = TTS_SPEED
    ) -> bool:
        try:
            wav_bytes = self.synthesize(text, voice=voice, speed=speed)
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "wb") as f:
                f.write(wav_bytes)
            return True
        except Exception as e:
            logger.error(f"[TTS] Error generating audio file {output_path}: {e}")
            return False

tts_service = TTS_Service()