"""기상청 격자 엑셀을 런타임용 CSV(data/kma_grid.csv)로 바꾼다. 데이터 준비용으로 한 번만 실행한다.

사용법:
    .venv/bin/python scripts/build_grid_csv.py                # data/ 안의 격자 xlsx를 자동으로 찾는다
    .venv/bin/python scripts/build_grid_csv.py <xlsx 경로>

왜 CSV로 바꾸나:
- 실행할 때 openpyxl(엑셀 라이브러리) 없이 표준 csv 모듈만으로 읽을 수 있다.
- 필요한 열만 남겨서 파일이 작아지고, git diff로 변경 내용을 볼 수 있다.
"""

import csv
import sys
import unicodedata
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "kma_grid.csv"
OUT_COLUMNS = ["code", "level1", "level2", "level3", "nx", "ny", "lon", "lat"]


def find_xlsx() -> Path:
    # macOS는 한글 파일명을 자모 분리형(NFD)으로 저장한다. 코드의 문자열(NFC)과 비교하려면 정규화가 필요하다.
    matches = sorted(p for p in (ROOT / "data").glob("*.xlsx")
                     if "격자_위경도" in unicodedata.normalize("NFC", p.name))
    if not matches:
        sys.exit("data/ 에서 '*격자_위경도*.xlsx' 파일을 찾지 못했습니다.")
    return matches[-1]  # 여러 개면 파일명 정렬상 마지막(보통 최신판)을 쓴다


def convert(xlsx_path: Path) -> int:
    ws = openpyxl.load_workbook(xlsx_path, read_only=True).worksheets[0]
    rows = ws.iter_rows(values_only=True)

    header = list(next(rows))
    col = {name: header.index(name) for name in
           ("행정구역코드", "1단계", "2단계", "3단계", "격자 X", "격자 Y", "경도(초/100)", "위도(초/100)")}

    def cell(row, name) -> str:
        value = row[col[name]]
        return "" if value is None else str(value).strip()  # 엑셀의 None/''를 ''로 통일

    count = 0
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(OUT_COLUMNS)
        for row in rows:
            if not row or not row[col["행정구역코드"]]:
                continue  # 빈 행 건너뛰기
            writer.writerow([
                cell(row, "행정구역코드"), cell(row, "1단계"), cell(row, "2단계"), cell(row, "3단계"),
                cell(row, "격자 X"), cell(row, "격자 Y"),
                cell(row, "경도(초/100)"), cell(row, "위도(초/100)"),
            ])
            count += 1
    return count


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else find_xlsx()
    n = convert(src)
    print(f"{src.name} -> {OUT_PATH.relative_to(ROOT)} ({n}행)")
