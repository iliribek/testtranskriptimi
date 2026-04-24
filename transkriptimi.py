"""
Transkriptim i skedarëve audio/video në shqip duke përdorur Azure Speech SDK.
"""

import os
import sys
import subprocess
import tempfile
import threading
from pathlib import Path

import json
import noisereduce as nr
import azure.cognitiveservices.speech as speechsdk
from openai import AzureOpenAI
from scipy.io import wavfile
from dotenv import load_dotenv


def transkrpto_whisper(shtegu_audio: str) -> str:
    """
    Transkrpton skedarin me Whisper (Azure OpenAI).
    Kthen tekstin e plotë të transkriptit.
    """
    çelësi = os.getenv("AZURE_OPENAI_KEY")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    deployment = os.getenv("AZURE_OPENAI_WHISPER_DEPLOYMENT", "whisper")

    klient = AzureOpenAI(
        api_key=çelësi,
        api_version="2024-06-01",
        azure_endpoint=endpoint,
    )

    print("\nDuke transkriptuar me Whisper... (prit deri sa të mbarojë)")
    with open(shtegu_audio, "rb") as f:
        rezultati = klient.audio.transcriptions.create(
            model=deployment,
            file=f,
            prompt="Transkriptim në gjuhën shqipe. Bisedë politike shqiptare.",
        )
    return rezultati.text


def paraproceso_audio(shtegu_wav: str) -> None:
    """Aplikon noisereduce mbi skedarin WAV për heqjen e zhurmës."""
    rate, audio = wavfile.read(shtegu_wav)
    audio_pastruar = nr.reduce_noise(
        y=audio.astype(float),
        sr=rate,
        stationary=False,
        prop_decrease=0.6,
    )
    wavfile.write(shtegu_wav, rate, audio_pastruar.astype(audio.dtype))


def kontrollo_ffmpeg():
    """Kontrollon nëse ffmpeg është instaluar."""
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def konverto_ne_wav(skedari_hyrjes: str) -> str:
    """
    Konverton skedarin audio/video në WAV 16kHz mono me ffmpeg.
    Kthen shtegun e skedarit WAV të përkohshëm.
    """
    print(f"Duke konvertuar '{skedari_hyrjes}' në WAV...")
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()

    komanda = [
        "ffmpeg",
        "-y",
        "-i", skedari_hyrjes,
        "-af", "highpass=f=80,lowpass=f=8000,afftdn=nf=-25,dynaudnorm=p=0.95",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        tmp.name,
    ]
    rezultati = subprocess.run(
        komanda, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    if rezultati.returncode != 0:
        os.unlink(tmp.name)
        gabim = rezultati.stderr.decode(errors="replace")
        raise RuntimeError(f"ffmpeg dështoi:\n{gabim}")

    print("Konvertimi u krye.")
    return tmp.name


def transkrpto(shtegu_audio: str, çelësi: str, rajoni: str) -> list[str]:
    """
    Transkrpton skedarin WAV me Azure Speech SDK (continuous recognition).
    Kthen listën e frazave të njohura.
    """
    konfig_fjala = speechsdk.SpeechConfig(subscription=çelësi, region=rajoni)
    konfig_fjala.speech_recognition_language = "sq-AL"
    konfig_fjala.enable_dictation()
    konfig_fjala.output_format = speechsdk.OutputFormat.Detailed

    konfig_audio = speechsdk.audio.AudioConfig(filename=shtegu_audio)
    njohësi = speechsdk.SpeechRecognizer(
        speech_config=konfig_fjala, audio_config=konfig_audio
    )

    frazat: list[str] = []
    ngjarje_mbarimit = threading.Event()

    def u_njoh(evt: speechsdk.SpeechRecognitionEventArgs):
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            teksti = evt.result.text.strip()
            if teksti:
                detaje = json.loads(evt.result.properties[
                    speechsdk.PropertyId.SpeechServiceResponse_JsonResult
                ])
                besueshmeria = detaje.get("NBest", [{}])[0].get("Confidence", 0)
                if besueshmeria >= 0.4:
                    frazat.append(teksti)
                    print(f"  ✓ [{besueshmeria:.2f}] {teksti}")
        elif evt.result.reason == speechsdk.ResultReason.NoMatch:
            pass  # heshtje ose audio e pakuptueshme

    def u_anulua(evt: speechsdk.SpeechRecognitionEventArgs):
        detaje = evt.result.cancellation_details
        if detaje.reason == speechsdk.CancellationReason.Error:
            print(f"\nGabim nga Azure: {detaje.error_details}")
            print("Kontrollo AZURE_SPEECH_KEY dhe AZURE_SPEECH_REGION në skedarin .env")
        ngjarje_mbarimit.set()

    def sesioni_mbaroi(evt: speechsdk.SessionEventArgs):
        ngjarje_mbarimit.set()

    njohësi.recognized.connect(u_njoh)
    njohësi.canceled.connect(u_anulua)
    njohësi.session_stopped.connect(sesioni_mbaroi)

    print("\nDuke transkriptuar... (prit deri sa të mbarojë)")
    njohësi.start_continuous_recognition_async().get()
    ngjarje_mbarimit.wait()
    njohësi.stop_continuous_recognition_async().get()

    return frazat


def main():
    skedari_hyrjes = "shembull1.WAV"

    if not os.path.isfile(skedari_hyrjes):
        print(f"Gabim: Skedari '{skedari_hyrjes}' nuk u gjet.")
        sys.exit(1)

    load_dotenv()
    çelësi = os.getenv("AZURE_SPEECH_KEY")
    rajoni = os.getenv("AZURE_SPEECH_REGION")

    if not çelësi or çelësi == "vendos_çelësin_tënd_këtu":
        print("Gabim: AZURE_SPEECH_KEY mungon në skedarin .env")
        print("Kopjo .env.example si .env dhe vendos çelësin tënd.")
        sys.exit(1)
    if not rajoni:
        print("Gabim: AZURE_SPEECH_REGION mungon në skedarin .env")
        sys.exit(1)

    # Gjithmonë konverto nëpër ffmpeg (aplikon filtrat edhe për WAV)
    if not kontrollo_ffmpeg():
        print("Gabim: ffmpeg nuk është instaluar.")
        sys.exit(1)
    shtegu_wav = konverto_ne_wav(skedari_hyrjes)
    paraproceso_audio(shtegu_wav)
    skedar_i_perkohshem = shtegu_wav

    try:
        frazat = transkrpto(shtegu_wav, çelësi, rajoni)
    finally:
        if skedar_i_perkohshem and os.path.exists(skedar_i_perkohshem):
            os.unlink(skedar_i_perkohshem)

    if not frazat:
        print("\nNuk u njoh asnjë fjalë. Kontrollo cilësinë e audios.")
        sys.exit(1)

    # Ruaj transkriptin
    shtegu_dalje = Path(skedari_hyrjes).stem + "_transkript.txt"
    teksti_final = " ".join(frazat)
    Path(shtegu_dalje).write_text(teksti_final, encoding="utf-8")

    print(f"\nTranskripti u ruajt në: {shtegu_dalje}")
    print(f"Gjithsej {len(frazat)} fraza të njohura.")


if __name__ == "__main__":
    main()
