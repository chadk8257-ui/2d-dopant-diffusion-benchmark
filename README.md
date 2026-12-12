# 반도체 도핑 공정을 위한 2차원 불순물 확산 시뮬레이션 알고리즘 성능 비교

연세대학교 2026년 2학기 고급알고리즘 개인 프로젝트 저장소입니다.
실리콘 웨이퍼 열처리 공정에서의 2차원 불순물(도펀트) 확산 방정식을 세 가지 수치해석·확률적 알고리즘으로 구현하고, 연산 속도·메모리 접근·수치적 안정성·오차율을 동일 조건에서 비교합니다.

## 1. 비교 알고리즘
1. **명시적 오일러법 (Explicit Euler)**: 1차 시간 전진 유한차분법(FTCS) 기반 격자 순회
2. **4차 룽게-쿠타법 (RK4)**: 4단계 기울기 가중 평균 기반 고정밀 격자 순회 (Ground Truth 기준)
3. **몬테카를로 무작위 행보 (Monte Carlo Random Walk)**: 개별 도펀트 입자의 브라운 운동 확률 시뮬레이션

## 2. 디렉터리 구조
- `src/simulation.cpp`: 격자 스케일링(Euler vs RK4) 및 몬테카를로 입자 스케일링 벤치마크
- `src/test_stability.cpp`: CFL 수(시간 간격 dt) 증가에 따른 발산 임계점 테스트
- `scripts/plot_results.py`: 실험 결과 CSV 기반 히트맵 및 성능 비교 그래프 생성
- `results/`: 실행 결과 CSV 데이터 및 시각화 PNG 그래프

## 3. 빌드 및 실행 방법

### (1) C++ 벤치마크 컴파일 및 실행
    g++ -O3 -std=c++17 src/simulation.cpp -o sim && ./sim
    g++ -O3 -std=c++17 src/test_stability.cpp -o test_stab && ./test_stab

### (2) Python 결과 그래프 시각화
    pip install matplotlib numpy pandas
    python3 scripts/plot_results.py
