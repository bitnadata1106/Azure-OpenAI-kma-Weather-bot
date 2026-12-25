"""지역명 → 기상청 격자 좌표(nx, ny) 변환.

기상청 초단기실황 API는 지역명이 아니라 격자 좌표만 받는다.
그래서 기상청이 공식으로 제공하는 격자 파일(data/kma_grid.csv, 전국 시도/시군구/읍면동 3,800여 개)에서
지역명을 찾아 좌표로 바꾼다. (기존 코드: 9개 도시 좌표를 딕셔너리에 직접 적어 두었다)

이름을 찾는 규칙:
1. 입력을 공백으로 나누고, 각 단어를 시도 → 시군구 → 읍면동 순서로 앞 단계부터 맞춘다. 예: "부산 중구"
2. 단계마다 다른 이름도 인정한다.
   - 시도는 줄임말 (서울, 경북, 전라북도 …)
   - 시군구/읍면동은 끝 글자(시/군/구/읍/면/동)를 뗀 이름 (해운대, 성산 …)
   - "전주시완산구" 같은 시+구 결합형은 시 부분(전주시, 전주)과 구 부분(완산구, 완산)도 인정
3. 같은 이름이 여러 곳에서 나오면 더 큰 행정구역을 우선한다.
4. 그래도 후보가 둘 이상이면 ambiguous, 하나도 없으면 not_found를 돌려준다.
"""

import csv
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

GRID_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "kma_grid.csv"

MAX_CANDIDATES = 10

# 시도 줄임말. 정식 명칭은 데이터 파일 기준(2026.09 갱신판)
SIDO_ALIASES: dict[str, set[str]] = {
    "서울특별시": {"서울", "서울시"},
    "부산광역시": {"부산", "부산시"},
    "대구광역시": {"대구", "대구시"},
    "인천광역시": {"인천", "인천시"},
    "대전광역시": {"대전", "대전시"},
    "울산광역시": {"울산", "울산시"},
    "세종특별자치시": {"세종", "세종시"},
    "경기도": {"경기"},
    "강원특별자치도": {"강원", "강원도"},
    "충청북도": {"충북"},
    "충청남도": {"충남"},
    "전북특별자치도": {"전북", "전라북도"},
    # 광주광역시와 전라남도가 합쳐졌다. "광주"는 경기도 광주시와 겹치므로 모호한 이름으로 처리된다.
    "전남광주통합특별시": {"전남", "전라남도", "광주", "광주광역시"},
    "경상북도": {"경북"},
    "경상남도": {"경남"},
    "제주특별자치도": {"제주", "제주도"},
}

ADMIN_SUFFIXES = ("시", "군", "구", "읍", "면", "동")
CITY_WITH_GU = re.compile(r"^(?P<city>.+시)(?P<gu>.+구)$")  # 예: 전주시완산구 → 전주시 + 완산구


# ==========================
# 데이터 구조
# ==========================
@dataclass(frozen=True)
class Region:
    code: str
    level1: str  # 시도
    level2: str  # 시군구 (없으면 "")
    level3: str  # 읍면동 (없으면 "")
    nx: int
    ny: int
    lat: float
    lon: float

    @property
    def parts(self) -> tuple[str, ...]:
        """비어 있지 않은 단계 이름들. 세종처럼 1·2단계 이름이 같으면 한 번만 쓴다."""
        result: list[str] = []
        for name in (self.level1, self.level2, self.level3):
            if name and (not result or result[-1] != name):
                result.append(name)
        return tuple(result)


@dataclass
class ResolveResult:
    status: Literal["found", "ambiguous", "not_found"]
    region: Region | None = None  # found일 때 조회에 쓸 대표 지역
    name: str = ""  # found일 때 사용자에게 보여줄 이름 (예: "전북특별자치도 전주시")
    candidates: list[str] = field(default_factory=list)  # ambiguous/not_found일 때 후보 이름


# ==========================
# 데이터 로드
# ==========================
@lru_cache(maxsize=1)  # 파일은 처음 한 번만 읽는다
def load_regions() -> tuple[Region, ...]:
    with GRID_CSV_PATH.open(encoding="utf-8") as f:
        return tuple(
            Region(
                code=row["code"],
                level1=row["level1"], level2=row["level2"], level3=row["level3"],
                nx=int(row["nx"]), ny=int(row["ny"]),
                lat=float(row["lat"]), lon=float(row["lon"]),
            )
            for row in csv.DictReader(f)
        )


# ==========================
# 이름 비교 규칙
# ==========================
def _strip_suffix(name: str) -> str | None:
    """'해운대구' → '해운대'. 떼고 나서 두 글자 미만이면 None (예: '중구' → '중'은 너무 짧아서 인정하지 않는다)."""
    if name.endswith(ADMIN_SUFFIXES) and len(name) - 1 >= 2:
        return name[:-1]
    return None


@lru_cache(maxsize=None)
def _name_forms(part: str, is_sido: bool) -> dict[str, str]:
    """한 단계 이름(part)을 가리킬 수 있는 표기들 → 그 표기가 가리키는 지역 이름.

    대부분은 part 자신을 가리킨다. 단, 시+구 결합형의 시 부분('전주')은
    '전주시완산구'가 아니라 '전주시'를 가리킨다. 그래야 완산구와 덕진구가 '전주시' 하나로 묶인다.
    """
    forms = {part: part}
    if is_sido:
        for alias in SIDO_ALIASES.get(part, ()):
            forms[alias] = part
        return forms

    if short := _strip_suffix(part):
        forms[short] = part

    if m := CITY_WITH_GU.match(part):
        city, gu = m["city"], m["gu"]
        for form in (city, _strip_suffix(city)):
            if form:
                forms[form] = city
        for form in (gu, _strip_suffix(gu)):
            if form:
                forms[form] = part
    return forms


def _match(tokens: list[str], region: Region) -> tuple[str, ...] | None:
    """tokens가 region의 단계 이름과 차례대로 맞으면, 마지막 단어가 가리키는 지역의 이름 경로를 돌려준다.

    예: tokens=['부산', '중구'], region=부산광역시/중구/중앙동 → ('부산광역시', '중구')
    """
    parts = region.parts
    level = 0
    place: tuple[str, ...] | None = None
    for token in tokens:
        while level < len(parts):
            forms = _name_forms(parts[level], is_sido=(level == 0))
            if token in forms:
                place = parts[:level] + (forms[token],)
                # '전주'처럼 결합형의 시 부분만 맞았으면 같은 단계에 아직 구 부분이 남아 있다.
                # 그래서 단계를 넘기지 않아야 '전주 완산구'가 맞는다.
                if forms[token] == parts[level]:
                    level += 1
                break
            level += 1
        else:
            return None  # 이 단어와 맞는 단계를 끝까지 못 찾음
    return place


def _normalize(text: str) -> list[str]:
    # NFC 정규화: macOS 등에서 들어온 자모 분리형 한글도 같은 글자로 비교되게 한다
    return unicodedata.normalize("NFC", text).split()


# ==========================
# 공개 함수
# ==========================
def resolve_location(query: str) -> ResolveResult:
    tokens = _normalize(query)
    if not tokens:
        return ResolveResult(status="not_found")

    # 1) 맞는 지역을 '이름 경로'별로 모은다. 같은 경로면 가장 상위(단계가 적은) 행을 대표로 쓴다.
    places: dict[tuple[str, ...], Region] = {}
    for region in load_regions():
        place = _match(tokens, region)
        if place is None:
            continue
        best = places.get(place)
        if best is None or len(region.parts) < len(best.parts):
            places[place] = region

    if not places:
        return ResolveResult(status="not_found", candidates=_suggest(tokens[-1]))

    # 2) 시도/시군구에서 찾았으면 읍면동 결과는 버린다 (예: '강서'는 강서구 우선, 강서동 제외)
    if any(len(p) <= 2 for p in places):
        places = {p: r for p, r in places.items() if len(p) <= 2}

    # 3) 한 후보가 다른 후보의 상위 지역이면 상위만 남긴다 (예: '제주' → 제주특별자치도 ⊃ 제주시)
    keys = list(places)
    top = [p for p in keys if not any(q != p and p[:len(q)] == q for q in keys)]

    if len(top) == 1:
        place = top[0]
        return ResolveResult(status="found", region=places[place], name=" ".join(place))

    names = sorted(" ".join(p) for p in top)
    return ResolveResult(status="ambiguous", candidates=names[:MAX_CANDIDATES])


def _suggest(token: str) -> list[str]:
    """못 찾았을 때: 이름에 token이 들어간 시군구를 우선, 없으면 읍면동을 제안한다."""
    if len(token) < 2:
        return []
    found: list[str] = []
    for want_level in (2, 3):
        for region in load_regions():
            parts = region.parts
            if len(parts) == want_level and token in parts[-1]:
                name = " ".join(parts)
                if name not in found:
                    found.append(name)
        if found:
            break
    return found[:5]
