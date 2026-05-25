"""
frontend/app.py
Streamlit 프론트엔드
실행: streamlit run frontend/app.py
"""

import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False

st.set_page_config(
    page_title="스마트 당뇨 케어",
    page_icon="🩺",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/predict"

LABEL_COLOR = {
    "정상":       "#2ecc71",
    "당뇨 전단계": "#f39c12",
    "당뇨병":     "#e74c3c",
}

# ──────────────────────────────────────────
# 헤더
# ──────────────────────────────────────────
st.markdown("""
    <h1 style='text-align:center; color:#2c3e50;'>🩺 스마트 당뇨 케어</h1>
    <p style='text-align:center; color:#7f8c8d; font-size:16px;'>
        혈당 데이터를 입력하면 AI가 당뇨 위험도를 분석하고 맞춤 건강 가이드를 제공합니다.
    </p>
    <hr>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────
# 입력 폼
# ──────────────────────────────────────────
st.subheader("📋 회원 정보 입력")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**기본 정보**")
    sex = st.radio("성별", options=[1, 2],
                   format_func=lambda x: "남성" if x == 1 else "여성",
                   horizontal=True)
    # 나이 최대 100으로 수정
    age = st.slider("나이 (세)", min_value=19, max_value=100, value=40)

    st.markdown("**신체 정보**")
    HE_ht = st.number_input("신장 (cm)", min_value=100.0, max_value=220.0,
                             value=165.0, step=0.1)
    HE_wt = st.number_input("체중 (kg)", min_value=30.0, max_value=200.0,
                             value=65.0, step=0.1)
    HE_wc = st.number_input("허리둘레 (cm)", min_value=40.0, max_value=200.0,
                             value=80.0, step=0.1)
    HE_BMI = HE_wt / ((HE_ht / 100) ** 2)
    st.info(f"📊 자동 계산된 BMI: **{HE_BMI:.2f}**")

with col2:
    st.markdown("**혈당 정보**")
    HE_glu = st.number_input("공복혈당 (mg/dL)", min_value=50, max_value=500,
                              value=100)

    # 당화혈색소: 모름 / 직접입력 선택
    st.markdown("**당화혈색소 (%)**")
    hba1c_option = st.radio(
        "당화혈색소 수치를 알고 계신가요?",
        options=["모름 (병원 미검사)", "직접 입력"],
        horizontal=True
    )

    if hba1c_option == "직접 입력":
        HE_HbA1c = st.number_input("당화혈색소 (%)", min_value=3.0,
                                    max_value=20.0, value=5.5, step=0.1)
        HE_HbA1c_known = True
    else:
        HE_HbA1c = 5.7  # 기본값
        HE_HbA1c_known = False
        st.caption("ℹ️ 당화혈색소를 모르는 경우 정상/전단계 경계값인 **5.7%**를 기본값으로 적용합니다. "
                   "정확한 분석을 위해 병원 검사 후 입력을 권장합니다.")

    st.markdown("**AI 가이드 설정 (선택)**")
    openai_key = st.text_input("OpenAI API Key (없으면 기본 가이드 제공)",
                                type="password", placeholder="sk-...")

# ──────────────────────────────────────────
# 분석 버튼
# ──────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
btn = st.button("🔍 혈당 위험도 분석하기", use_container_width=True, type="primary")

# ──────────────────────────────────────────
# 결과 출력
# ──────────────────────────────────────────
if btn:
    payload = {
        "sex":            sex,
        "age":            age,
        "HE_glu":         HE_glu,
        "HE_HbA1c":       HE_HbA1c,
        "HE_HbA1c_known": HE_HbA1c_known,
        "HE_ht":          HE_ht,
        "HE_wt":          HE_wt,
        "HE_wc":          HE_wc,
        "HE_BMI":         HE_BMI,
        "openai_api_key": openai_key
    }

    with st.spinner("AI가 분석 중입니다..."):
        try:
            res = requests.post(API_URL, json=payload, timeout=30)
            res.raise_for_status()
            result = res.json()
        except requests.exceptions.ConnectionError:
            st.error("❌ 백엔드 서버에 연결할 수 없습니다.\n"
                     "`uvicorn backend.main:app --reload` 를 먼저 실행해주세요.")
            st.stop()
        except Exception as e:
            st.error(f"❌ 오류 발생: {e}")
            st.stop()

    st.markdown("<hr>", unsafe_allow_html=True)
    st.subheader("📊 분석 결과")

    final_text = result["final_text"]
    risk_score = result["risk_score"]
    color      = LABEL_COLOR[final_text]
    rf_prob    = result["rf_prob"]

    # 당화혈색소 기본값 안내
    if not result["hba1c_known"]:
        st.warning(f"ℹ️ 당화혈색소 미입력으로 기본값 {result['hba1c_used']}%가 적용되었습니다. "
                   "실제 수치 입력 시 더 정확한 결과를 얻을 수 있습니다.")

    # 판정 결과 배지
    icon = "✅" if final_text == "정상" else "⚠️" if final_text == "당뇨 전단계" else "🚨"
    st.markdown(f"""
        <div style='text-align:center; padding:20px; border-radius:12px;
                    background:{color}22; border:2px solid {color};'>
            <h2 style='color:{color}; margin:0;'>{icon} {final_text}</h2>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 위험도 인디케이터
    st.markdown("**위험도 인디케이터**")
    st.markdown("""
        <div style='display:flex; justify-content:space-between;
                    font-size:13px; color:#555; margin-bottom:4px;'>
            <span>😊 좋음</span><span>😟 나쁨</span>
        </div>
    """, unsafe_allow_html=True)
    st.progress(risk_score / 100)
    st.caption(f"위험도 점수: {risk_score}/100")

    # 모델별 판정
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**모델별 판정 결과**")
    m1, m2, m3 = st.columns(3)
    label_map = {1: "정상", 2: "당뇨 전단계", 3: "당뇨병"}
    m1.metric("🌲 Random Forest", label_map[result["rf_label"]])
    m2.metric("📐 SVM",           label_map[result["svm_label"]])
    m3.metric("👥 KNN",           label_map[result["knn_label"]])

    # 확률 분포
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Random Forest 확률 분포**")
    p1, p2, p3 = st.columns(3)
    p1.metric("정상",        f"{rf_prob[0]*100:.1f}%")
    p2.metric("당뇨 전단계", f"{rf_prob[1]*100:.1f}%")
    p3.metric("당뇨병",      f"{rf_prob[2]*100:.1f}%")

    # ── Explainable AI (SHAP) ──────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**🔍 AI 판단 근거 (Explainable AI)**")
    st.caption("각 변수가 판정 결과에 얼마나 영향을 미쳤는지 보여줍니다. "
               "양수(+)는 위험도를 높이는 방향, 음수(-)는 낮추는 방향입니다.")

    shap_data  = result["shap_values"]
    label_idx  = result["final_label"] - 1  # 0-based
    class_key  = f"shap_class{result['final_label']}"

    feat_names = [d["feature_kr"] for d in shap_data]
    shap_vals  = [d[class_key] for d in shap_data]
    feat_vals  = [d["value"] for d in shap_data]

    # 절댓값 기준 정렬
    sorted_idx = sorted(range(len(shap_vals)),
                        key=lambda i: abs(shap_vals[i]), reverse=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    colors  = ["#e74c3c" if v > 0 else "#2ecc71"
               for v in [shap_vals[i] for i in sorted_idx]]
    bars = ax.barh(
        [f"{feat_names[i]}\n(입력값: {feat_vals[i]:.1f})" for i in sorted_idx],
        [shap_vals[i] for i in sorted_idx],
        color=colors
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP 값 (영향도)")
    ax.set_title(f"'{final_text}' 판정에 대한 변수별 영향도")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # AI 건강 가이드
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**🤖 AI 맞춤 건강 가이드**")
    st.info(result["advice"])

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("⚠️ 본 서비스는 참고용이며 의학적 진단을 대체하지 않습니다. "
               "이상 수치가 발견되면 전문의와 상담하세요.")
