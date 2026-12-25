#!/usr/bin/env python3
"""
Qui parle ? - Serveur STT Wyoming avec reconnaissance du locuteur.

Home Assistant envoie l'audio de la commande vocale a ce serveur.
En parallele :
  1. on reconnait qui parle grace aux empreintes vocales rangees dans
     voix/<Prenom>/*.wav ;
  2. on transcrit l'audio avec ElevenLabs si une cle est fournie, sinon avec
     le serveur Whisper local.
Puis on met a jour l'entree input_select.qui_parle dans Home Assistant AVANT
de renvoyer le texte, pour que GLaDOS reponde avec la bonne personnalite.
En cas de doute : la personne par defaut (DEFAULT_SPEAKER).

Facultatif (reglage VOIX) : un second serveur Wyoming, de synthese vocale,
repond avec une voix Piper differente selon la personne qui parle.

Copyright (c) 2026 estocdiken - licence MIT (voir LICENSE-CODE).
"""

import asyncio
import io
import logging
import os
import time
import wave
from functools import partial
from pathlib import Path

import aiohttp
import numpy as np
import sherpa_onnx
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.tts import Synthesize, SynthesizeVoice

# ---------------------------------------------------------------- Reglages
PORT = int(os.getenv("PORT", "10301"))
HA_URL = os.getenv("HA_URL", "").rstrip("/")
HA_TOKEN = os.getenv("HA_TOKEN", "")
HA_ENTITY = os.getenv("HA_ENTITY", "input_select.qui_parle")
PERSONNES = [p.strip() for p in os.getenv("PERSONNES", "Moi").split(",") if p.strip()]
DEFAULT_SPEAKER = os.getenv("DEFAULT_SPEAKER", PERSONNES[0])

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_MODEL = os.getenv("ELEVENLABS_MODEL", "scribe_v1")
LANGUAGE = os.getenv("LANGUAGE", "fr")

FALLBACK_HOST = os.getenv("FALLBACK_HOST", "127.0.0.1")
FALLBACK_PORT = int(os.getenv("FALLBACK_PORT", "10300"))

MODEL_PATH = os.getenv("MODEL_PATH", "/models/speaker.onnx")
DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
VOICES_DIR = DATA_DIR / "voix"          # voix/<Prenom>/*.wav, un dossier par personne
INBOX_DIR = DATA_DIR / "enregistrements"  # derniers enregistrements, a trier
INBOX_MAX = int(os.getenv("INBOX_MAX", "200"))

THRESHOLD = float(os.getenv("THRESHOLD", "0.50"))  # score minimum pour accepter
MARGIN = float(os.getenv("MARGIN", "0.05"))        # ecart minimum avec le 2e
MIN_SECONDS = float(os.getenv("MIN_SECONDS", "1.0"))
# Ajoute la personne reconnue au debut du texte, ex. "[Homme] quelle heure est-il ?".
# Utile car Home Assistant fige la consigne de l'agent pendant une conversation :
# le repere, lui, accompagne chaque message.
REPERE_PERSONNE = os.getenv("REPERE_PERSONNE", "0").strip().lower() in ("1", "true", "oui", "yes")

# Voix par personne (facultatif) : "Prenom=voix[@locuteur][*aigu], ..."
# ex. "Papa=fr_FR-glados-medium, Maman=fr_FR-siwis-medium, Enfant=fr_FR-upmc-medium@jessica*1.15"
VOIX_BRUT = os.getenv("VOIX", "").strip()
TTS_PORT = int(os.getenv("TTS_PORT", "10302"))
PIPER_HOST = os.getenv("PIPER_HOST", "127.0.0.1")
PIPER_PORT = int(os.getenv("PIPER_PORT", "10200"))

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("qui-parle")


def lire_voix(brut: str) -> dict[str, tuple[str, str | None, float]]:
    """Transforme le reglage VOIX en {prenom: (voix, locuteur, facteur)}."""
    voix = {}
    for morceau in brut.split(","):
        if "=" not in morceau:
            continue
        nom, reste = (x.strip() for x in morceau.split("=", 1))
        facteur = 1.0
        if "*" in reste:
            reste, f = reste.split("*", 1)
            facteur = float(f)
        locuteur = None
        if "@" in reste:
            reste, locuteur = reste.split("@", 1)
        voix[nom] = (reste.strip(), locuteur.strip() if locuteur else None, facteur)
    return voix


VOIX = lire_voix(VOIX_BRUT)
DERNIER = {"qui": None}  # derniere personne reconnue par ce programme


# ---------------------------------------------------------------- Empreintes
class SpeakerId:
    """Calcule les empreintes vocales et compare aux voix enregistrees."""

    def __init__(self, model_path: str) -> None:
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=model_path, num_threads=2, debug=False, provider="cpu"
        )
        if not config.validate():
            raise RuntimeError(f"Modele invalide : {model_path}")
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        self.cache: dict[str, tuple[float, np.ndarray]] = {}
        self.centroids: dict[str, np.ndarray] = {}
        self.signature = None
        self.lock = asyncio.Lock()

    def embed(self, samples: np.ndarray, rate: int) -> np.ndarray:
        stream = self.extractor.create_stream()
        stream.accept_waveform(sample_rate=rate, waveform=samples)
        stream.input_finished()
        if not self.extractor.is_ready(stream):
            raise RuntimeError("Audio trop court pour l'empreinte")
        emb = np.array(self.extractor.compute(stream), dtype=np.float32)
        return emb / (np.linalg.norm(emb) + 1e-9)

    def reload_if_needed(self) -> None:
        """Relit voix/<Nom>/*.wav si un fichier a ete ajoute, modifie ou supprime."""
        files = sorted(VOICES_DIR.glob("*/*.wav"))
        signature = tuple((str(f), f.stat().st_mtime) for f in files)
        if signature == self.signature:
            return
        self.signature = signature
        by_person: dict[str, list[np.ndarray]] = {}
        for f in files:
            mtime = f.stat().st_mtime
            cached = self.cache.get(str(f))
            if cached and cached[0] == mtime:
                emb = cached[1]
            else:
                try:
                    samples, rate = read_wav(f)
                    emb = self.embed(samples, rate)
                except Exception as err:  # fichier abime ou trop court
                    log.warning("Voix ignoree %s : %s", f.name, err)
                    continue
                self.cache[str(f)] = (mtime, emb)
            by_person.setdefault(f.parent.name, []).append(emb)
        self.centroids = {}
        for person, embs in by_person.items():
            c = np.mean(embs, axis=0)
            self.centroids[person] = c / (np.linalg.norm(c) + 1e-9)
        log.info(
            "Voix chargees : %s",
            ", ".join(f"{p} ({len(e)})" for p, e in by_person.items()) or "aucune",
        )

    def identify(self, samples: np.ndarray, rate: int) -> tuple[str, dict]:
        self.reload_if_needed()
        if not self.centroids:
            return DEFAULT_SPEAKER, {}
        emb = self.embed(samples, rate)
        scores = {p: float(np.dot(emb, c)) for p, c in self.centroids.items()}
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best, best_score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        if best_score < THRESHOLD or (best_score - second) < MARGIN:
            return DEFAULT_SPEAKER, scores
        return best, scores


# ---------------------------------------------------------------- Outils audio
def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        rate, width, channels = w.getframerate(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(w.getnframes())
    return pcm_to_float(raw, width, channels), rate


def pcm_to_float(raw: bytes, width: int, channels: int) -> np.ndarray:
    if width != 2:
        raise ValueError(f"Format audio non gere (largeur {width})")
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples


def to_wav_bytes(raw: bytes, rate: int, width: int, channels: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(raw)
    return buf.getvalue()


def save_to_inbox(wav: bytes, speaker: str, text: str) -> None:
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    short = "".join(c if c.isalnum() else "_" for c in text[:40]).strip("_")
    (INBOX_DIR / f"{stamp}_{speaker}_{short}.wav").write_bytes(wav)
    files = sorted(INBOX_DIR.glob("*.wav"))
    for old in files[:-INBOX_MAX]:
        old.unlink(missing_ok=True)


# ---------------------------------------------------------------- Transcription
async def transcribe_elevenlabs(session: aiohttp.ClientSession, wav: bytes) -> str:
    form = aiohttp.FormData()
    form.add_field("model_id", ELEVENLABS_MODEL)
    form.add_field("language_code", LANGUAGE)
    form.add_field("tag_audio_events", "false")
    form.add_field("file", wav, filename="audio.wav", content_type="audio/wav")
    async with session.post(
        "https://api.elevenlabs.io/v1/speech-to-text",
        headers={"xi-api-key": ELEVENLABS_API_KEY},
        data=form,
        timeout=aiohttp.ClientTimeout(total=15),
    ) as resp:
        if resp.status != 200:
            raise RuntimeError(f"ElevenLabs HTTP {resp.status} : {await resp.text()}")
        data = await resp.json()
        return (data.get("text") or "").strip()


async def transcribe_fallback(raw: bytes, rate: int, width: int, channels: int) -> str:
    async with AsyncTcpClient(FALLBACK_HOST, FALLBACK_PORT) as client:
        await client.write_event(Transcribe(language=LANGUAGE).event())
        await client.write_event(AudioStart(rate=rate, width=width, channels=channels).event())
        step = rate * width * channels  # morceaux d'1 seconde
        for i in range(0, len(raw), step):
            await client.write_event(
                AudioChunk(rate=rate, width=width, channels=channels, audio=raw[i : i + step]).event()
            )
        await client.write_event(AudioStop().event())
        while True:
            event = await asyncio.wait_for(client.read_event(), timeout=30)
            if event is None:
                raise RuntimeError("Le STT de secours a coupe la connexion")
            if Transcript.is_type(event.type):
                return Transcript.from_event(event).text.strip()


async def transcribe(session, raw, rate, width, channels) -> str:
    wav = to_wav_bytes(raw, rate, width, channels)
    if ELEVENLABS_API_KEY:
        try:
            return await transcribe_elevenlabs(session, wav)
        except Exception as err:
            log.warning("ElevenLabs en echec (%s), bascule sur le STT local", err)
    return await transcribe_fallback(raw, rate, width, channels)


# ---------------------------------------------------------------- Home Assistant
async def set_speaker_in_ha(session: aiohttp.ClientSession, speaker: str) -> None:
    if not (HA_URL and HA_TOKEN):
        log.warning("HA_URL ou HA_TOKEN manquant : Qui parle non mis a jour")
        return
    async with session.post(
        f"{HA_URL}/api/services/input_select/select_option",
        headers={"Authorization": f"Bearer {HA_TOKEN}"},
        json={"entity_id": HA_ENTITY, "option": speaker},
        timeout=aiohttp.ClientTimeout(total=5),
    ) as resp:
        if resp.status >= 300:
            log.warning("Home Assistant HTTP %s : %s", resp.status, await resp.text())


# ---------------------------------------------------------------- Serveur Wyoming
class Handler(AsyncEventHandler):
    def __init__(self, info: Info, speaker_id: SpeakerId, session, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.info = info
        self.speaker_id = speaker_id
        self.session = session
        self.audio = bytearray()
        self.rate, self.width, self.channels = 16000, 2, 1

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.info.event())
            return True
        if Transcribe.is_type(event.type):
            return True
        if AudioStart.is_type(event.type):
            start = AudioStart.from_event(event)
            self.rate, self.width, self.channels = start.rate, start.width, start.channels
            self.audio = bytearray()
            return True
        if AudioChunk.is_type(event.type):
            self.audio.extend(AudioChunk.from_event(event).audio)
            return True
        if AudioStop.is_type(event.type):
            text = await self.process(bytes(self.audio))
            await self.write_event(Transcript(text=text).event())
            return False
        return True

    async def process(self, raw: bytes) -> str:
        t0 = time.monotonic()
        rate, width, channels = self.rate, self.width, self.channels
        seconds = len(raw) / (rate * width * channels)

        async def who() -> tuple[str, dict]:
            if seconds < MIN_SECONDS:
                return DEFAULT_SPEAKER, {}
            try:
                samples = pcm_to_float(raw, width, channels)
                async with self.speaker_id.lock:
                    return await asyncio.to_thread(self.speaker_id.identify, samples, rate)
            except Exception as err:
                log.warning("Reconnaissance impossible : %s", err)
                return DEFAULT_SPEAKER, {}

        # Reconnaissance et transcription EN PARALLELE
        (speaker, scores), text = await asyncio.gather(
            who(), transcribe(self.session, raw, rate, width, channels)
        )
        DERNIER["qui"] = speaker
        # Qui parle est mis a jour AVANT de rendre le texte a Home Assistant
        try:
            await set_speaker_in_ha(self.session, speaker)
        except Exception as err:
            log.warning("Mise a jour Home Assistant impossible : %s", err)

        log.info(
            "%.1fs d'audio -> %s %s en %.2fs | %s",
            seconds,
            speaker,
            {k: round(v, 3) for k, v in scores.items()},
            time.monotonic() - t0,
            text,
        )
        try:
            save_to_inbox(to_wav_bytes(raw, rate, width, channels), speaker, text)
        except Exception as err:
            log.warning("Sauvegarde de l'enregistrement impossible : %s", err)
        if REPERE_PERSONNE and text:
            return f"[{speaker}] {text}"
        return text


# ---------------------------------------------------------------- Voix par personne
async def speaker_now(session) -> str:
    """Lit la liste Qui parle dans Home Assistant (valeur la plus fiable)."""
    if HA_URL and HA_TOKEN:
        try:
            async with session.get(
                f"{HA_URL}/api/states/{HA_ENTITY}",
                headers={"Authorization": f"Bearer {HA_TOKEN}"},
                timeout=aiohttp.ClientTimeout(total=3),
            ) as resp:
                if resp.status == 200:
                    return (await resp.json()).get("state") or DEFAULT_SPEAKER
        except Exception as err:
            log.warning("Lecture de Qui parle impossible : %s", err)
    return DERNIER["qui"] or DEFAULT_SPEAKER


class TtsHandler(AsyncEventHandler):
    def __init__(self, info: Info, session, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.info = info
        self.session = session

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.info.event())
            return True
        if not Synthesize.is_type(event.type):
            return True
        text = Synthesize.from_event(event).text
        qui = await speaker_now(self.session)
        voix, locuteur, facteur = VOIX.get(qui) or VOIX.get(DEFAULT_SPEAKER) or next(iter(VOIX.values()))
        t0 = time.monotonic()
        async with AsyncTcpClient(PIPER_HOST, PIPER_PORT) as client:
            await client.write_event(
                Synthesize(text=text, voice=SynthesizeVoice(name=voix, speaker=locuteur)).event()
            )
            while True:
                ev = await asyncio.wait_for(client.read_event(), timeout=60)
                if ev is None:
                    raise RuntimeError("Piper a coupe la connexion")
                if AudioStart.is_type(ev.type):
                    a = AudioStart.from_event(ev)
                    ev = AudioStart(rate=int(a.rate * facteur), width=a.width, channels=a.channels).event()
                elif AudioChunk.is_type(ev.type):
                    c = AudioChunk.from_event(ev)
                    ev = AudioChunk(rate=int(c.rate * facteur), width=c.width, channels=c.channels, audio=c.audio).event()
                await self.write_event(ev)
                if AudioStop.is_type(ev.type):
                    break
        log.info("Voix %s pour %s en %.2fs | %s", voix + (f"@{locuteur}" if locuteur else ""), qui, time.monotonic() - t0, text)
        return False


async def main() -> None:
    for person in PERSONNES:
        (VOICES_DIR / person).mkdir(parents=True, exist_ok=True)
    INBOX_DIR.mkdir(parents=True, exist_ok=True)

    speaker_id = SpeakerId(MODEL_PATH)
    speaker_id.reload_if_needed()

    attribution = Attribution(name="qui-parle", url="")
    info = Info(
        asr=[
            AsrProgram(
                name="qui-parle",
                description="Transcription + reconnaissance du locuteur",
                attribution=attribution,
                installed=True,
                version="1.0",
                models=[
                    AsrModel(
                        name="qui-parle",
                        description="Transcription + empreintes vocales",
                        attribution=attribution,
                        installed=True,
                        languages=[LANGUAGE],
                        version="1.0",
                    )
                ],
            )
        ]
    )

    async with aiohttp.ClientSession() as session:
        server = AsyncServer.from_uri(f"tcp://0.0.0.0:{PORT}")
        log.info("Qui parle ? pret sur le port %s", PORT)
        taches = [server.run(partial(Handler, info, speaker_id, session))]
        if VOIX:
            tts_info = Info(
                tts=[
                    TtsProgram(
                        name="qui-parle-voix",
                        description="Une voix differente selon la personne qui parle",
                        attribution=attribution,
                        installed=True,
                        version="1.0",
                        voices=[
                            TtsVoice(
                                name="selon-qui-parle",
                                description="Voix choisie selon la personne qui parle",
                                attribution=attribution,
                                installed=True,
                                version="1.0",
                                languages=[LANGUAGE],
                            )
                        ],
                    )
                ]
            )
            tts_server = AsyncServer.from_uri(f"tcp://0.0.0.0:{TTS_PORT}")
            log.info(
                "Voix par personne pretes sur le port %s : %s",
                TTS_PORT,
                ", ".join(f"{p} -> {v[0]}" + (f"@{v[1]}" if v[1] else "") + (f" x{v[2]}" if v[2] != 1 else "") for p, v in VOIX.items()),
            )
            taches.append(tts_server.run(partial(TtsHandler, tts_info, session)))
        await asyncio.gather(*taches)


if __name__ == "__main__":
    asyncio.run(main())
