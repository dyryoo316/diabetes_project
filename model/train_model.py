"""
train_model.py
당뇨 위험도 예측 모델 학습 및 저장
실행: python model/train_model.py
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import shap

# ──────────────────────────────────────────
# 1. 데이터 로드
# ──────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "knhanes_diabetes_selected.csv")

df = pd.read_csv(DATA_PATH)
print(f"데이터 로드 완료: {df.shape}")
print("\n라벨 분포:")
print(df["HE_DM_HbA1c"].value_counts().sort_index())
print("  1 = 정상 / 2 = 당뇨 전단계 / 3 = 당뇨병\n")

# ──────────────────────────────────────────
# 2. 피처 / 타겟 분리
# ──────────────────────────────────────────
FEATURES = ["sex", "age", "HE_glu", "HE_HbA1c",
            "HE_ht", "HE_wt", "HE_wc", "HE_BMI"]
# DE1_dg, DE1_pr, DE1_32 제거 (정답 누설 변수)

FEATURE_NAMES_KR = {
    "sex":      "성별",
    "age":      "나이",
    "HE_glu":   "공복혈당",
    "HE_HbA1c": "당화혈색소",
    "HE_ht":    "신장",
    "HE_wt":    "체중",
    "HE_wc":    "허리둘레",
    "HE_BMI":   "BMI"
}

TARGET = "HE_DM_HbA1c"

X = df[FEATURES]
y = df[TARGET]

# ──────────────────────────────────────────
# 3. 학습 / 테스트 분할
# ──────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ──────────────────────────────────────────
# 4. 스케일러
# ──────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ──────────────────────────────────────────
# 5. 모델 학습
# ──────────────────────────────────────────

# 5-1. Random Forest
print("=" * 40)
print("[1/3] Random Forest 학습 중...")
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
print("Random Forest 결과:")
print(classification_report(y_test, rf_pred,
      target_names=["정상", "전단계", "당뇨병"]))

importances = pd.Series(rf.feature_importances_, index=FEATURES)
print("변수 중요도 (상위 5개):")
print(importances.sort_values(ascending=False).head())

# 5-2. SVM
print("\n[2/3] SVM 학습 중...")
svm = SVC(
    kernel="rbf", C=10, gamma="scale",
    class_weight="balanced",
    probability=True, random_state=42
)
svm.fit(X_train_scaled, y_train)
svm_pred = svm.predict(X_test_scaled)
print("SVM 결과:")
print(classification_report(y_test, svm_pred,
      target_names=["정상", "전단계", "당뇨병"]))

# 5-3. KNN
print("[3/3] KNN 학습 중...")
knn = KNeighborsClassifier(
    n_neighbors=7, weights="distance",
    metric="euclidean", n_jobs=-1
)
knn.fit(X_train_scaled, y_train)
knn_pred = knn.predict(X_test_scaled)
print("KNN 결과:")
print(classification_report(y_test, knn_pred,
      target_names=["정상", "전단계", "당뇨병"]))

# ──────────────────────────────────────────
# 6. SHAP Explainer 생성 및 저장
# ──────────────────────────────────────────
print("\nSHAP Explainer 생성 중...")
explainer = shap.TreeExplainer(rf)

# 배경 데이터로 소규모 샘플 사용 (속도 최적화)
background = shap.sample(X_train, 100, random_state=42)

# explainer와 배경 데이터, 피처명 저장
SAVE_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(SAVE_DIR, exist_ok=True)

with open(os.path.join(SAVE_DIR, "shap_explainer.pkl"), "wb") as f:
    pickle.dump(explainer, f)
with open(os.path.join(SAVE_DIR, "shap_background.pkl"), "wb") as f:
    pickle.dump(background, f)

# ──────────────────────────────────────────
# 7. 모델 저장
# ──────────────────────────────────────────
with open(os.path.join(SAVE_DIR, "rf_model.pkl"),  "wb") as f:
    pickle.dump(rf, f)
with open(os.path.join(SAVE_DIR, "svm_model.pkl"), "wb") as f:
    pickle.dump(svm, f)
with open(os.path.join(SAVE_DIR, "knn_model.pkl"), "wb") as f:
    pickle.dump(knn, f)
with open(os.path.join(SAVE_DIR, "scaler.pkl"),    "wb") as f:
    pickle.dump(scaler, f)
with open(os.path.join(SAVE_DIR, "features.pkl"),  "wb") as f:
    pickle.dump({"features": FEATURES, "names_kr": FEATURE_NAMES_KR}, f)

print("\n모델 저장 완료!")
print(f"  저장 위치: {SAVE_DIR}")
