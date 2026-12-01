# 이미지 생성
import base64
import binascii
import os
import time
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from PIL import Image, UnidentifiedImageError


# 파일 불러오기
LAB_DIR = Path(__file__).resolve().parent
BASE_DIR = LAB_DIR.parent
OUTPUT_DIR = LAB_DIR / "outputs"

load_dotenv(BASE_DIR / ".env")
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("기본 디렉터리의 .env에서 OPENAI_API_KEY를 찾을 수 없습니다.")

# client 생성
client = OpenAI(api_key=api_key)

# 모델지정
MODEL = "gpt-image-2"
IMAGE_SIZE = "1536x1024"
EXPECTED_SIZE = (1536, 1024)
IMAGE_QUALITY = "medium"
BASE_IMAGE_PATH = OUTPUT_DIR / "science_festival_base.png"

POSTER_PROMPT = """
중학교 봄 과학 축제 포스터에 사용할 글자가 없는 가로형 배경 일러스트.
밝은 아이보리 배경, 파란 격자무늬 모서리, 망원경, 행성 모형,
현미경, 새싹이 자라는 친환경 실험 장치가 조화롭게 배치되어 있다.
깔끔한 평면 벡터와 부드러운 3차원 질감을 결합하고,
위쪽에는 나중에 제목을 넣을 넓고 깨끗한 여백을 남긴다.
오른쪽 아래에는 나중에 새 요소를 추가할 수 있도록 단순한 빈 공간을 남긴다.
글자, 숫자, 학교 로고, 워터마크, 사람 얼굴은 넣지 않는다.
""".strip()

#-------------------------------------------------------------------
# 이미지 생성 전달
def decode_png(
    image_base64: str | None,
    expected_size: tuple[int, int],
) -> bytes:
    if not image_base64:
        raise ValueError("이미지 데이터가 반환되지 않았습니다.")

    try:
        # 파이썬에서 제공하는 b64decode 사용
        # 3자리 코드로 되어야 에러가 안뜸.
        image_bytes = base64.b64decode(image_base64, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("반환된 이미지 데이터를 디코딩할 수 없습니다.") from error

    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image.load()
            if image.format != "PNG":
                raise ValueError("반환된 이미지가 PNG 형식이 아닙니다.")
            if image.size != expected_size:
                raise ValueError(
                    f"반환 이미지 크기가 예상과 다릅니다: {image.size}"
                )
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("디코딩 결과가 유효한 이미지가 아닙니다.") from error

    return image_bytes

#-------------------------------------------------------------------
# 이미지 생성,체크
def generate_poster() -> Path:
    started_at = time.perf_counter()
    result = client.images.generate(
        model=MODEL,
        prompt=POSTER_PROMPT,
        size=IMAGE_SIZE,
        quality=IMAGE_QUALITY,
        output_format="png",
    )

    image_item = result.data[0] if result.data else None
    image_base64 = getattr(image_item, "b64_json", None)
    image_bytes = decode_png(image_base64, EXPECTED_SIZE)

    # 응답 검사가 끝난 뒤에만 출력 디렉터리와 파일을 만듭니다.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BASE_IMAGE_PATH.write_bytes(image_bytes)
    elapsed = time.perf_counter() - started_at

    print(f"생성 파일: {BASE_IMAGE_PATH.resolve()}")
    print(f"이미지 크기: {IMAGE_SIZE}")
    print(f"생성 품질: {IMAGE_QUALITY}")
    print(f"소요 시간: {elapsed:.2f}초")
    return BASE_IMAGE_PATH

#-------------------------------------------------------------------
def main() -> None:
    try:
        generate_poster()
    except (ValueError, OSError) as error:
        print(f"저장 오류: {error}")
    except OpenAIError:
        # 상세 API 오류에는 요청 정보가 포함될 수 있으므로 일반 메시지만 표시합니다.
        print("생성 오류: 이미지 생성 요청을 완료하지 못했습니다.")
    except KeyboardInterrupt:
        print("\n사용자가 실행을 중단했습니다.")


if __name__ == "__main__":
    main()
