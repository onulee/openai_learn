from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
BASE_DIR = LAB_DIR.parent
OUTPUT_DIR = LAB_DIR / "outputs"


print(LAB_DIR)
print(BASE_DIR)
print(OUTPUT_DIR)