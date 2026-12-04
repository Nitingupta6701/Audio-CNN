import base64
import binascii
import io
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model import AudioCNN

DEFAULT_MODEL_PATH = Path(os.environ.get("MODEL_PATH", "models/best_model.pth"))


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_htk_mel_filterbank(
    n_freqs: int,
    f_min: float,
    f_max: float,
    n_mels: int,
    sample_rate: int,
) -> torch.Tensor:
    """Pure-PyTorch HTK triangular mel filterbank matching torchaudio defaults."""
    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs)
    m_min = 2595.0 * math.log10(1.0 + (f_min / 700.0))
    m_max = 2595.0 * math.log10(1.0 + (f_max / 700.0))
    m_pts = torch.linspace(m_min, m_max, n_mels + 2)
    f_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    return torch.clamp(torch.min(down_slopes, up_slopes), min=0.0)


class AudioProcessor:
    """Computes MelSpectrogram + AmplitudeToDB in pure PyTorch without torchaudio."""

    def __init__(
        self,
        sample_rate: int = 22050,
        n_fft: int = 1024,
        hop_length: int = 512,
        n_mels: int = 128,
        f_min: float = 0.0,
        f_max: float = 11025.0,
    ):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.window = torch.hann_window(n_fft)
        self.fb = _build_htk_mel_filterbank(
            n_freqs=n_fft // 2 + 1,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            sample_rate=sample_rate,
        )

    def process_audio_chunk(self, audio_data: np.ndarray) -> torch.Tensor:
        waveform = torch.from_numpy(audio_data).float().unsqueeze(0)
        spec_complex = torch.stft(
            input=waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window.to(waveform.device),
            center=True,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        power_spec = spec_complex.abs().pow(2.0)
        mel_spec = torch.matmul(
            power_spec.transpose(-1, -2), self.fb.to(waveform.device)
        ).transpose(-1, -2)
        db_spec = 10.0 * torch.log10(torch.clamp(mel_spec, min=1e-10))
        return db_spec.unsqueeze(0)


class InferenceRequest(BaseModel):
    audio_data: str


class AudioClassifier:
    """Loads the trained AudioCNN checkpoint and runs local CPU/GPU inference."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self.device = resolve_device()
        self.classes: list[str] = []
        self.model: AudioCNN | None = None
        self.audio_processor = AudioProcessor()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load_model(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at '{self.model_path}'. "
                "Run 'python train.py' first to train and save best_model.pth."
            )

        checkpoint = torch.load(
            self.model_path, map_location=self.device, weights_only=True
        )
        self.classes = list(checkpoint["classes"])

        model = AudioCNN(num_classes=len(self.classes))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()
        self.model = model
        print(f"Loaded model from '{self.model_path}' on device '{self.device}'")

    def predict(self, audio_bytes: bytes) -> dict:
        if not self.is_loaded:
            self.load_model()
        assert self.model is not None

        audio_data, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")

        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)

        if sample_rate != 44100:
            audio_data = librosa.resample(
                y=audio_data, orig_sr=sample_rate, target_sr=44100
            )

        spectrogram = self.audio_processor.process_audio_chunk(audio_data)
        spectrogram = spectrogram.to(self.device)

        with torch.no_grad():
            output, feature_maps = self.model(
                spectrogram, return_feature_maps=True
            )

            output = torch.nan_to_num(output)
            probabilities = torch.softmax(output, dim=1)
            top_k = min(3, len(self.classes))
            top3_probs, top3_indices = torch.topk(probabilities[0], top_k)

            predictions = [
                {"class": self.classes[idx.item()], "confidence": prob.item()}
                for prob, idx in zip(top3_probs, top3_indices)
            ]

            viz_data = {}
            for name, tensor in feature_maps.items():
                if tensor.dim() == 4:  # [batch_size, channels, height, width]
                    aggregated_tensor = torch.mean(tensor, dim=1)
                    squeezed_tensor = aggregated_tensor.squeeze(0)
                    numpy_array = squeezed_tensor.cpu().numpy()
                    clean_array = np.nan_to_num(numpy_array)
                    viz_data[name] = {
                        "shape": list(clean_array.shape),
                        "values": clean_array.tolist(),
                    }

            spectrogram_np = spectrogram.squeeze(0).squeeze(0).cpu().numpy()
            clean_spectrogram = np.nan_to_num(spectrogram_np)

            max_samples = 8000
            waveform_sample_rate = 44100
            if len(audio_data) > max_samples:
                step = len(audio_data) // max_samples
                waveform_data = audio_data[::step]
            else:
                waveform_data = audio_data

        return {
            "predictions": predictions,
            "visualization": viz_data,
            "input_spectrogram": {
                "shape": list(clean_spectrogram.shape),
                "values": clean_spectrogram.tolist(),
            },
            "waveform": {
                "values": waveform_data.tolist(),
                "sample_rate": waveform_sample_rate,
                "duration": len(audio_data) / waveform_sample_rate,
            },
        }


classifier = AudioClassifier()


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        classifier.load_model()
    except FileNotFoundError as exc:
        print(f"Warning: {exc}")
    yield


app = FastAPI(title="Audio CNN Local Inference API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": classifier.is_loaded,
        "model_path": str(classifier.model_path),
        "device": str(classifier.device),
    }


@app.post("/inference")
def inference(request: InferenceRequest):
    try:
        audio_bytes = base64.b64decode(request.audio_data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail="Invalid base64-encoded audio_data."
        ) from exc

    try:
        return classifier.predict(audio_bytes)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to process audio file: {exc}"
        ) from exc


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
