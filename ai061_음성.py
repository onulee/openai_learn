
# transcribe_baseline.py - 1/2
# 경로, 환경 변수, WAV 검사와 실행 시간 측정에 필요한 모듈을 불러옵니다.
import os
import time
import wave
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError


LAB_DIR = Path(__file__).resolve().parent
BASE_DIR = LAB_DIR.parent
INPUT_PATH = LAB_DIR / "inputs" / "meeting_sample.wav"
OUTPUT_DIR = LAB_DIR / "outputs"
BASELINE_PATH = OUTPUT_DIR / "transcript_baseline.txt"

# 문서의 25MB 제한을 넘지 않도록 25,000,000바이트를 상한으로 사용합니다.
MAX_AUDIO_BYTES = 25_000_000
SUPPORTED_SUFFIXES = {".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm"}

#---------------------------------------------------------
# open AI 연결
def create_client() -> OpenAI:
    """공통 .env에서 API 키를 읽고 클라이언트를 만듭니다."""
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("기본 디렉터리의 .env에서 OPENAI_API_KEY를 찾을 수 없습니다.")
    return OpenAI(api_key=api_key)

#---------------------------------------------------------
# 음성파일 체크 - 지원형식,크기, 정보반환
def validate_audio_file() -> dict[str, int | float]:
    """지원 형식·크기를 검사하고 WAV의 기본 오디오 정보를 반환합니다."""
    if not INPUT_PATH.is_file():
        raise FileNotFoundError("inputs 폴더에서 meeting_sample.wav를 찾을 수 없습니다.")

    suffix = INPUT_PATH.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError("지원되는 오디오 형식이 아닙니다.")

    size_bytes = INPUT_PATH.stat().st_size
    if size_bytes == 0:
        raise ValueError("오디오 파일이 비어 있습니다.")
    if size_bytes > MAX_AUDIO_BYTES:
        raise ValueError("오디오 파일은 25MB 이하여야 합니다.")

    metadata: dict[str, int | float] = {"size_bytes": size_bytes}
    if suffix == ".wav":
        try:
            with wave.open(str(INPUT_PATH), "rb") as wav_file:
                frame_rate = wav_file.getframerate()  # 오디오 특성을 뽑아옴.
                frame_count = wav_file.getnframes()
                channels = wav_file.getnchannels()
                sample_width = wav_file.getsampwidth()
        except (wave.Error, EOFError) as error:
            raise ValueError("정상적인 WAV 파일이 아닙니다.") from error

        if frame_rate <= 0 or frame_count <= 0 or channels <= 0 or sample_width <= 0:
            raise ValueError("WAV 파일의 오디오 정보가 올바르지 않습니다.")

        metadata.update(
            {
                "duration_seconds": frame_count / frame_rate,
                "frame_rate": frame_rate,
                "channels": channels,
                "sample_width": sample_width,
            }
        )

    return metadata

#-----------------------------------------------------


# transcribe_baseline.py - 2/2
# 같은 오디오를 이후 개선 전사와 비교할 수 있도록 기준 결과를 저장합니다.
def transcribe_baseline() -> str:
    metadata = validate_audio_file()
    client = create_client()
    started_at = time.perf_counter()

    with INPUT_PATH.open("rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            language="ko",
        )

    transcript_text = (getattr(transcription, "text", "") or "").strip()
    if not transcript_text:
        raise ValueError("기본 전사 텍스트가 비어 있습니다.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(transcript_text, encoding="utf-8")

    elapsed = time.perf_counter() - started_at
    print(f"파일 크기:{metadata['size_bytes']:,}바이트")
    if "duration_seconds" in metadata:
        print(f"녹음 길이:{metadata['duration_seconds']:.1f}초")
    print(f"기본 전사:{transcript_text}")
    print(f"저장 파일:{BASELINE_PATH.resolve()}")
    print(f"소요 시간:{elapsed:.2f}초")
    return transcript_text

#-----------------------------------------------------

if __name__ == "__main__":
    try:
        transcribe_baseline()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"입력·설정 오류:{error}")
    except OpenAIError:
        # API 키, 요청 본문과 오디오 바이트를 콘솔에 노출하지 않습니다.
        print("API 오류: 기본 전사 요청을 완료하지 못했습니다.")