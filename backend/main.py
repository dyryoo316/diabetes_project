"""
backend/main.py
FastAPI 백엔드 서버
실행: uvicorn backend.main:app --reload
"""

import pickle
import os
import numpy as np
import shap
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI(title="스마트 당뇨 케어 API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ──────────────────────────────────────────
# 모델 로드
# ──────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")

def load(name):
    with open(os.path.join(MODEL_DIR, name), "rb") as f:
        return pickle.load(f)

try:
    rf         = load("rf_model.pkl")
    svm        = load("svm_model.pkl")
    knn        = load("knn_model.pkl")
    scaler     = load("scaler.pkl")
    explainer  = load("shap_explainer.pkl")
    feat_info  = load("features.pkl")
    FEATURES   = feat_info["features"]
    NAMES_KR   = feat_info["names_kr"]
    print("모델 로드 성공")
except FileNotFoundError as e:
    raise RuntimeError(f"모델 파일 없음: {e}. train_model.py 먼저 실행하세요.")

# ──────────────────────────────────────────
# 요청 스키마
# ──────────────────────────────────────────
class UserInput(BaseModel):
    sex:            int
    age:            int
    HE_glu:         float
    HE_HbA1c:       float   # 모름이면 5.7 (기본값)
    HE_HbA1c_known: bool    # True=직접입력, False=기본값 사용
    HE_ht:          float
    HE_wt:          float
    HE_wc:          float
    HE_BMI:         float
    openai_api_key: str = ""

# ──────────────────────────────────────────
# 상수
# ──────────────────────────────────────────
LABEL_MAP  = {1: "정상", 2: "당뇨 전단계", 3: "당뇨병"}
SCORE_MAP  = {1: 15, 2: 55, 3: 90}
HBAC_DEFAULT = 5.7  # 정상/전단계 경계값 (중립적 기본값)

def make_feature(data: UserInput):
    hba1c = data.HE_HbA1c if data.HE_HbA1c_known else HBAC_DEFAULT
    return np.array([[
        data.sex, data.age, data.HE_glu, hba1c,
        data.HE_ht, data.HE_wt, data.HE_wc, data.HE_BMI
    ]])

# ──────────────────────────────────────────
# SHAP 분석
# ──────────────────────────────────────────
def get_shap_values(X):
    """SHAP value 계산 후 한국어 변수명으로 반환"""
    import numpy as np
    shap_vals = explainer.shap_values(X)
    if isinstance(shap_vals, list):
        sv1 = shap_vals[0][0]
        sv2 = shap_vals[1][0]
        sv3 = shap_vals[2][0]
    else:
        sv1 = shap_vals[0, :, 0]
        sv2 = shap_vals[0, :, 1]
        sv3 = shap_vals[0, :, 2]
    result = []
    for i, feat in enumerate(FEATURES):
        result.append({
            "feature":     feat,
            "feature_kr":  NAMES_KR[feat],
            "shap_class1": float(sv1[i]),
            "shap_class2": float(sv2[i]),
            "shap_class3": float(sv3[i]),
            "value":       float(X[0][i])
        })
    return result

# ──────────────────────────────────────────
# AI 건강 가이드
# ──────────────────────────────────────────
def get_ai_advice(data: UserInput, label: str,
                  risk_score: int, api_key: str) -> str:
    if not api_key:
        return get_default_advice(label, data)
    try:
        client  = OpenAI(api_key=api_key)
        sex_str = "남성" if data.sex == 1 else "여성"
        bmi_str = (f"저체중(BMI {data.HE_BMI:.1f})" if data.HE_BMI < 18.5
                   else f"정상(BMI {data.HE_BMI:.1f})" if data.HE_BMI < 23
                   else f"과체중(BMI {data.HE_BMI:.1f})" if data.HE_BMI < 25
                   else f"비만(BMI {data.HE_BMI:.1f})")
        age_group = ("청년" if data.age < 40
                     else "중년" if data.age < 60 else "노년")
        prompt = f"""
당신은 당뇨 전문 건강 어드바이저입니다.
아래 사용자의 개인 정보를 꼼꼼히 반영하여 맞춤형 건강 가이드를 작성해주세요.

[사용자 상세 정보]
- 성별: {sex_str} / 나이: {data.age}세 ({age_group})
- 공복혈당: {data.HE_glu} mg/dL
- 당화혈색소: {data.HE_HbA1c if data.HE_HbA1c_known else '미입력(기본값 적용)'}%
- 체형: {bmi_str} / 허리둘레: {data.HE_wc} cm
- 당뇨 판정: {label} (위험도 {risk_score}/100)

[작성 지침]
1. 이 사람의 나이, 성별, 체형을 반영한 맞춤 설명 1~2문장
2. 현재 수치 기반 식이 조언 2가지 (구체적 음식 포함)
3. 이 사람에게 맞는 운동 추천 2가지 (강도/빈도 포함)
4. 가장 주의해야 할 점 1가지

친절하고 구체적으로, 250자 이내로 작성해주세요.
"""
        res = OpenAI(api_key=api_key).chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500, temperature=0.7
        )
        return res.choices[0].message.content
    except Exception:
        return get_default_advice(label, data)

def get_default_advice(label: str, data: UserInput) -> str:
    """성별/나이/BMI 반영한 상세 기본 가이드"""
    sex_str   = "남성" if data.sex == 1 else "여성"
    age       = data.age
    bmi       = data.HE_BMI
    glu       = data.HE_glu
    wc        = data.HE_wc

    # 체형 판단
    if bmi >= 25:
        weight_tip = "체중 감량이 혈당 개선에 매우 효과적입니다. 5% 감량을 목표로 하세요."
    elif bmi < 18.5:
        weight_tip = "저체중 상태입니다. 균형 잡힌 영양 섭취에 집중하세요."
    else:
        weight_tip = "현재 체중을 유지하면서 근육량을 늘리는 것이 좋습니다."

    # 나이별 운동 팁
    if age < 40:
        exercise_tip = "주 4회 이상 유산소+근력 운동을 병행하세요."
    elif age < 60:
        exercise_tip = "주 3회 빠르게 걷기(30분) + 가벼운 근력 운동을 하세요."
    else:
        exercise_tip = "무릎에 무리 없는 수영, 자전거, 걷기를 주 3회 하세요."

    # 혈당별 식이 팁
    if glu >= 126:
        diet_tip = "백미·빵·과자 등 정제 탄수화물을 즉시 줄이고 현미·잡곡으로 바꾸세요."
    elif glu >= 100:
        diet_tip = "단순당(음료수, 과자)을 줄이고 식이섬유가 풍부한 채소를 늘리세요."
    else:
        diet_tip = "균형 잡힌 식단을 유지하고 폭식을 피하세요."

    # 허리둘레 경고
    wc_warn = ""
    if (sex_str == "남성" and wc >= 90) or (sex_str == "여성" and wc >= 85):
        wc_warn = f"\n⚠️ 허리둘레({wc}cm)가 복부비만 기준을 초과했습니다. 복부 지방 감량이 우선입니다."

    guides = {
        "정상": (
            f"✅ 현재 혈당은 정상 범위입니다. 지금의 생활습관을 유지하는 것이 중요합니다.\n"
            f"🥗 식이: {diet_tip}\n"
            f"🏃 운동: {exercise_tip}\n"
            f"⚖️ 체형: {weight_tip}\n"
            f"📅 연 1회 정기 혈당 검사를 권장합니다.{wc_warn}"
        ),
        "당뇨 전단계": (
            f"⚠️ 혈당이 정상보다 높습니다. 지금 관리하면 당뇨병으로의 진행을 막을 수 있습니다.\n"
            f"🥗 식이: {diet_tip}\n"
            f"🏃 운동: {exercise_tip}\n"
            f"⚖️ 체형: {weight_tip}\n"
            f"📅 6개월 내 병원 재검진을 강력히 권장합니다.{wc_warn}"
        ),
        "당뇨병": (
            f"🚨 당뇨병으로 판정되었습니다. 반드시 전문의 상담을 받으세요.\n"
            f"🥗 식이: {diet_tip}\n"
            f"🏃 운동: {exercise_tip} (운동 전후 혈당 체크 필수)\n"
            f"⚖️ 체형: {weight_tip}\n"
            f"📅 즉시 병원 방문 및 정기적 혈당 자가 측정을 하세요.{wc_warn}"
        )
    }
    return guides.get(label, "건강 관리에 주의하세요.")

# ──────────────────────────────────────────
# 엔드포인트
# ──────────────────────────────────────────
@app.get("/")
def root():
    return {"message": "스마트 당뇨 케어 API 실행 중"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: UserInput):
    X        = make_feature(data)
    X_scaled = scaler.transform(X)

    rf_label  = int(rf.predict(X)[0])
    svm_label = int(svm.predict(X_scaled)[0])
    knn_label = int(knn.predict(X_scaled)[0])
    rf_prob   = rf.predict_proba(X)[0].tolist()

    votes       = [rf_label, svm_label, knn_label]
    final_label = max(set(votes), key=votes.count)
    final_text  = LABEL_MAP[final_label]
    risk_score  = SCORE_MAP[final_label]

    # SHAP
    shap_result = get_shap_values(X)

    # AI 가이드
    advice = get_ai_advice(data, final_text, risk_score, data.openai_api_key)

    return {
        "final_label":    final_label,
        "final_text":     final_text,
        "risk_score":     risk_score,
        "rf_label":       rf_label,
        "svm_label":      svm_label,
        "knn_label":      knn_label,
        "rf_prob":        rf_prob,
        "advice":         advice,
        "shap_values":    shap_result,
        "hba1c_used":     data.HE_HbA1c if data.HE_HbA1c_known else HBAC_DEFAULT,
        "hba1c_known":    data.HE_HbA1c_known,
    }
