# 🩺 스마트 당뇨 케어 AI 어드바이저

국민건강영양조사(KNHANES) 데이터를 기반으로 당뇨 위험도를 예측하고  
개인 맞춤형 건강 가이드를 제공하는 AI 플랫폼입니다.

---

## 📌 프로젝트 구조

```
diabetes_project/
├── data/                  # 학습 데이터 (별도 제공)
│   └── knhanes_diabetes_selected.csv
├── model/
│   └── train_model.py     # 모델 학습 스크립트
├── backend/
│   └── main.py            # FastAPI 백엔드 서버
├── frontend/
│   └── app.py             # Streamlit 프론트엔드
└── requirements.txt       # 패키지 목록
```

---

## ⚙️ 설치 및 실행 방법

### 1. 가상환경 생성 및 활성화
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

### 2. 패키지 설치
```bash
pip install -r requirements.txt
```

### 3. 데이터 파일 배치
`data/` 폴더에 `knhanes_diabetes_selected.csv` 파일을 넣어주세요.

### 4. 모델 학습
```bash
python model/train_model.py
```

### 5. 백엔드 서버 실행 (터미널 1)
```bash
uvicorn backend.main:app --reload
```

### 6. 프론트엔드 실행 (터미널 2)
```bash
streamlit run frontend/app.py
```

브라우저에서 `http://localhost:8501` 접속

---

## 🤖 사용 모델

| 모델 | 역할 |
|------|------|
| Random Forest | 메인 분류 모델 + 변수 중요도 |
| SVM | 보조 분류 모델 |
| KNN | 유사 그룹 비교 |

---

## 📊 시스템 구조

```
사용자 입력 (Streamlit)
       ↓
FastAPI 백엔드 (/predict)
       ↓
ML 모델 예측 + SHAP 분석
       ↓
맞춤형 건강 가이드 생성
       ↓
결과 화면 출력
```

---

## 👥 팀원

| 이름 | 역할 |
|------|------|
| 류다연 | 모델 학습, UI 구성 |
| 박가현 | 데이터 수집 및 처리, 모델 학습 |
| 이승희 | 데이터 처리, UI 구성 |

---

## ⚠️ 주의사항

본 서비스는 참고용이며 의학적 진단을 대체하지 않습니다.
