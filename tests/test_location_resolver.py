"""
지역명 → 격자 좌표 변환 테스트 (data/kma_grid.csv 실제 파일 사용, 네트워크 없음).
"""

import pytest

from tools.location_resolver import load_regions, resolve_location


def test_grid_file_loaded():
    regions = load_regions()
    assert len(regions) == 3839
    assert all(r.nx > 0 and r.ny > 0 for r in regions)


@pytest.mark.parametrize(
    "query, expected_name, expected_grid",
    [
        ("서울", "서울특별시", (60, 127)),                       # 시도 줄임말
        ("서울특별시", "서울특별시", (60, 127)),                 # 정식 명칭
        ("부산 중구", "부산광역시 중구", (97, 74)),              # 여러 단어로 범위 좁히기
        ("전주", "전북특별자치도 전주시", (63, 89)),             # 시+구 결합형의 시 부분 → 시로 묶임
        ("전주 완산구", "전북특별자치도 전주시완산구", (63, 89)),  # 시 부분 다음에 같은 단계의 구 부분
        ("완산구", "전북특별자치도 전주시완산구", (63, 89)),      # 결합형의 구 부분
        ("해운대", "부산광역시 해운대구", (99, 75)),             # 끝 글자(구) 뗀 이름
        ("제주", "제주특별자치도", (52, 38)),                   # 상위(도)와 하위(제주시)가 겹치면 상위
        ("서귀포 성산읍", "제주특별자치도 서귀포시 성산읍", (60, 37)),
        ("세종", "세종특별자치시", (66, 103)),                  # 1·2단계 이름이 같은 지역
        ("이어도", "이어도", (28, 8)),                          # 2단계가 없는 지역
        ("  서울   종로구 ", "서울특별시 종로구", (60, 127)),    # 공백 정리
    ],
)
def test_found(query, expected_name, expected_grid):
    result = resolve_location(query)
    assert result.status == "found"
    assert result.name == expected_name
    assert (result.region.nx, result.region.ny) == expected_grid


@pytest.mark.parametrize(
    "query, expected_candidates",
    [
        ("중구", ["대구광역시 중구", "대전광역시 중구", "부산광역시 중구", "서울특별시 중구", "울산광역시 중구"]),
        ("광주", ["경기도 광주시", "전남광주통합특별시"]),       # 광주광역시가 통합된 데이터라 경기 광주와 겹침
        ("고성", ["강원특별자치도 고성군", "경상남도 고성군"]),
    ],
)
def test_ambiguous(query, expected_candidates):
    result = resolve_location(query)
    assert result.status == "ambiguous"
    assert result.candidates == expected_candidates
    assert result.region is None


def test_ambiguous_candidates_are_capped():
    result = resolve_location("중앙동")  # 전국에 수십 곳
    assert result.status == "ambiguous"
    assert len(result.candidates) == 10


def test_upper_level_wins_over_dong():
    # '성산'은 창원시성산구(시군구)와 성산읍(읍면동)이 겹친다 → 더 큰 행정구역 우선
    assert resolve_location("성산").name == "경상남도 창원시성산구"


def test_short_suffix_is_not_stripped():
    # '중구'에서 '구'를 떼면 '중' 한 글자 → 인정하지 않으므로 '중'으로는 찾을 수 없다
    assert resolve_location("중").status == "not_found"


@pytest.mark.parametrize(
    "query, expected_suggestions",
    [
        ("해운", ["부산광역시 해운대구"]),
        ("없는도시", []),
        ("", []),
    ],
)
def test_not_found(query, expected_suggestions):
    result = resolve_location(query)
    assert result.status == "not_found"
    assert result.candidates == expected_suggestions
