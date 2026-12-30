
@'
# Motion Pet

> 🚧 **Work in Progress**
>
> 현재 개발 및 실험이 진행 중인 프로젝트입니다.
> 기능과 모델 구조는 향후 변경될 수 있습니다.

## 프로젝트 소개

Motion Pet은 카메라를 통해 사용자의 행동을 실시간으로 인식하고,
인식된 행동에 따라 캐릭터의 표정과 상태가 변화하는
인터랙티브 AI Pet 프로젝트입니다.

YOLO Pose를 활용하여 사용자의 관절 좌표를 추출하고,
GRU 기반 시계열 분류 모델과 규칙 기반 알고리즘을 결합하여
사용자의 제스처를 인식합니다.

## 주요 기능

- 실시간 사용자 자세 추정
- 관절 좌표 기반 제스처 데이터 수집 및 전처리
- GRU 기반 시계열 행동 분류
- 규칙 기반 행동 인식 보정
- 행동에 따른 캐릭터 표정 변화
- 사용자 위치에 따른 시선 추적
- 자연스러운 표정 전환 및 눈 깜빡임
- 일정 시간 동안 움직임이 없을 경우 수면 상태 전환

## 시스템 구조

```mermaid
flowchart TD
    A[Webcam] --> B[YOLO Pose]
    B --> C[Keypoint Extraction]
    C --> D[Preprocessing]
    D --> E[GRU Model]
    D --> F[Motion Analysis]
    E --> G[Hybrid Decision]
    F --> G
    G --> H[Pet Controller]
    H --> I[Character Animation]
```

## 행동 인식

| Gesture | Pet Response |
|---|---|
| Idle | 기본 표정 |
| Wave | 기쁜 표정 |
| Face Cover | 걱정하는 표정 |
| Chin Rest | 호기심 어린 표정 |

Sleep은 모델이 분류하는 행동이 아니라,
일정 시간 동안 Idle 상태가 지속될 때 전환되는 캐릭터 상태입니다.

## 기술 스택

- Python 3.12
- PyTorch
- YOLO11 Pose
- OpenCV
- NumPy
- GRU

## 실행 방법

학습된 모델 가중치 및 하이브리드 보정 설정이 필요합니다.

```bash
python src/run_pet_hybrid_v2.py
```

카메라 및 관절 인식 결과 표시:

```bash
python src/run_pet_hybrid_v2.py --show-camera
```

## 개발 환경

- OS: Windows
- GPU: NVIDIA GeForce RTX 5050
- Python: 3.12.10
- CUDA 기반 GPU 가속

## 개발 진행 상황

- [x] 실시간 관절 좌표 추출
- [x] 제스처 데이터 수집
- [x] 데이터 전처리
- [x] GRU 모델 학습
- [x] 하이브리드 행동 인식
- [x] 캐릭터 애니메이션
- [x] 자동 수면 상태 전환
- [ ] Wave 인식 성능 개선
- [ ] 실시간 행동 분류 안정화
- [ ] 추가 제스처 및 캐릭터 반응 구현
- [ ] 캐릭터 디자인 개선
- [ ] 독립 실행 애플리케이션 개발

## 현재 한계

일부 제스처의 실시간 인식 성능이 충분하지 않으며,
특히 Wave 행동의 인식 성능을 개선할 필요가 있습니다.

수집 데이터, 학습된 모델 가중치 및 실험 결과는
현재 저장소에 포함되어 있지 않습니다.

본 프로젝트는 지속적으로 개발 및 개선될 예정입니다.
'@ | Set-Content -Encoding utf8 README.md
