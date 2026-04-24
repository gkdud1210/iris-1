import os
import streamlit as st
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image as PILImage
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="EyeOClock - 홍채 데이터 분석",
    page_icon="👁",
    layout="wide",
)

DATA_PATH = "totalData.xlsx"
DATA_ID_PATH = "totalData_id.xlsx"

IRIS_PATTERN_COLS = [
    'brain_defect', 'brain_lacuna', 'brain_d_l', 'brain_normal', 'brain_spoke', 'brain_spot',
    'kidney_defect', 'kidney_lacuna', 'kidney_d_l', 'kidney_normal', 'kidney_spoke', 'kidney_spot',
    'liver_defect', 'liver_lacuna', 'liver_d_l', 'liver_normal', 'liver_spoke', 'liver_spot',
    'lung_defect', 'lung_lacuna', 'lung_d_l', 'lung_normal', 'lung_spoke', 'lung_spot',
    'absorption', 'cholesterol', 'stress',
]

HEALTH_COLS = [
    'height', 'weight ', 'bmi', 'systolic_bp', 'diastolic_bp',
    'hemoglobin', 'Glucose', 'total_chol', 'high_chol', 'triglyceride', 'low_chol',
    'creatinine', 'egfr', 'AST', 'ALT', 'GTP\n', 'age',
    'survey_stress', 'survey_depression', 'survey_diabetes', 'survey_dementia', 'survey_liver',
]

HEALTH_LABELS = {
    'height': '신장(cm)', 'weight ': '체중(kg)', 'bmi': 'BMI',
    'systolic_bp': '수축기 혈압', 'diastolic_bp': '이완기 혈압',
    'hemoglobin': '헤모글로빈', 'Glucose': '혈당', 'total_chol': '총 콜레스테롤',
    'high_chol': 'HDL 콜레스테롤', 'triglyceride': '중성지방', 'low_chol': 'LDL 콜레스테롤',
    'creatinine': '크레아티닌', 'egfr': 'eGFR(신사구체여과율)', 'AST': 'AST(간효소)',
    'ALT': 'ALT(간효소)', 'GTP\n': 'GTP(간효소)', 'age': '나이',
    'survey_stress': '스트레스 점수', 'survey_depression': '우울 점수',
    'survey_diabetes': '당뇨 점수', 'survey_dementia': '치매 점수', 'survey_liver': '간 점수',
}

PATTERN_LABELS = {
    'brain_defect': '뇌-결함', 'brain_lacuna': '뇌-공백', 'brain_d_l': '뇌-결함+공백',
    'brain_normal': '뇌-정상', 'brain_spoke': '뇌-방사형', 'brain_spot': '뇌-점',
    'kidney_defect': '신장-결함', 'kidney_lacuna': '신장-공백', 'kidney_d_l': '신장-결함+공백',
    'kidney_normal': '신장-정상', 'kidney_spoke': '신장-방사형', 'kidney_spot': '신장-점',
    'liver_defect': '간-결함', 'liver_lacuna': '간-공백', 'liver_d_l': '간-결함+공백',
    'liver_normal': '간-정상', 'liver_spoke': '간-방사형', 'liver_spot': '간-점',
    'lung_defect': '폐-결함', 'lung_lacuna': '폐-공백', 'lung_d_l': '폐-결함+공백',
    'lung_normal': '폐-정상', 'lung_spoke': '폐-방사형', 'lung_spot': '폐-점',
    'absorption': '흡수링', 'cholesterol': '콜레스테롤링', 'stress': '스트레스링',
}


@st.cache_data
def load_data():
    df = pd.read_excel(DATA_PATH, sheet_name='byid')
    df.columns = df.columns.str.strip()
    df = df.rename(columns={'weight ': 'weight', 'GTP\n': 'GTP'})
    return df

@st.cache_data
def load_ttest_data():
    kidney = pd.read_excel(DATA_ID_PATH, sheet_name='tTest_kidney')
    brain = pd.read_excel(DATA_ID_PATH, sheet_name='tTest_brain')
    return kidney, brain


def clean_labels(df):
    df.columns = df.columns.str.strip()
    return df


# ── Iris Diagnosis Pipeline ───────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_diagnosis_models():
    import sys
    if BASE_DIR not in sys.path:
        sys.path.insert(0, BASE_DIR)
    from EyeOClock.findRadius.model.UNet import UNet as UNetModel
    import EyeOClock.modelUtil as util
    from tensorflow.keras import models as keras_models

    pupil_unet = UNetModel(nClasses=1, input_height=480, input_width=640)
    pupil_unet.load_weights(os.path.join(BASE_DIR, "EyeOClock/findRadius/model/h5/unet_pupil_weight.h5"))

    iris_unet = UNetModel(nClasses=1, input_height=480, input_width=640)
    iris_unet.load_weights(os.path.join(BASE_DIR, "EyeOClock/findRadius/model/h5/unet_iris_640_480_weight.h5"))

    custom_objs = {
        'HardSwish': util.HardSwish,
        'DropConnect': util.DropConnect,
        'RectifiedAdam': util.RectifiedAdam,
        'Relu6': util.Relu6,
    }
    pattern_model = keras_models.load_model(
        os.path.join(BASE_DIR, "EyeOClock/organPattern/pattern_efficientnet-b1.h5"),
        custom_objects=custom_objs,
        compile=False,
    )
    unknown_model = keras_models.load_model(
        os.path.join(BASE_DIR, "EyeOClock/unknown/unknown_mobilenetv3.h5"),
        custom_objects=custom_objs,
        compile=False,
    )
    return pupil_unet, iris_unet, pattern_model, unknown_model


def run_iris_diagnosis(pil_image):
    import cv2
    from EyeOClock.findRadius.find_pupil_radius import FindRadius
    from EyeOClock.organPattern.getOrganRegion import getOrganRegion

    INPUT_W, INPUT_H, PATTERN_SZ = 640, 480, 240

    pupil_unet, iris_unet, pattern_model, _ = load_diagnosis_models()

    img_resized = pil_image.resize((INPUT_W, INPUT_H), resample=PILImage.BICUBIC)
    img_np = np.array(img_resized, dtype="float") / 255.0
    data = np.expand_dims(img_np, axis=0)

    pupil_pred = pupil_unet.predict(data, batch_size=1)
    iris_pred = iris_unet.predict(data, batch_size=1)

    pupil_mask = np.where(pupil_pred[0, :, :, 0] > 0.5, 255, 0).astype(np.uint8)
    iris_mask = np.where(iris_pred[0, :, :, 0] > 0.5, 255, 0).astype(np.uint8)

    try:
        fr = FindRadius(pupilSeg=pupil_mask, irisSeg=iris_mask)
        cX, cY, anw_radius, iris_radius = fr.RadiusAndCentor()
    except Exception as e:
        raise ValueError(f"홍채 영역을 인식하지 못했습니다. 더 선명한 사진을 사용해주세요. (원인: {e})")

    img_bgr = cv2.cvtColor(np.array(img_resized), cv2.COLOR_RGB2BGR)
    organ_imgs = getOrganRegion(img_bgr, pupil_mask, iris_mask, cX, cY, anw_radius, iris_radius, PATTERN_SZ, PATTERN_SZ)

    organs = ['brain', 'kidney', 'liver', 'lung']
    organ_arr = np.array([organ_imgs[o] for o in organs], dtype="float") / 255.0

    preds = pattern_model.predict(organ_arr, batch_size=4)

    results = {o: preds[i] * 100 for i, o in enumerate(organs)}
    display_imgs = {o: PILImage.fromarray(organ_imgs[o].astype(np.uint8)) for o in organs}

    return results, display_imgs


# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("👁 EyeOClock")
st.sidebar.caption("홍채 패턴 기반 건강 데이터 분석")
st.sidebar.divider()

page = st.sidebar.radio(
    "메뉴",
    ["개요 및 데이터", "상관관계 분석", "t-검정", "ANOVA", "산점도 탐색", "홍채 진단"],
    index=0,
)


# ── Load data ─────────────────────────────────────────────────────────────────
df = load_data()
iris_cols = [c for c in IRIS_PATTERN_COLS if c.rstrip() in df.columns]
health_cols = [c for c in HEALTH_COLS if c.strip() in df.columns]
df.columns = df.columns.str.strip()
iris_cols = [c for c in IRIS_PATTERN_COLS if c.strip() in df.columns]
health_cols = [c for c in HEALTH_COLS if c.strip() in df.columns]
health_cols_clean = [c.strip() for c in health_cols]


# ══════════════════════════════════════════════════════════════════════════════
if page == "개요 및 데이터":
    st.title("👁 EyeOClock — 홍채 데이터 분석 대시보드")
    st.markdown("""
    홍채(Iris) 이미지에서 추출한 **장기별 패턴 데이터**와 **건강 지표** 간의 통계적 관계를 탐색합니다.
    분석 대상 장기: **뇌 · 신장 · 간 · 폐**
    패턴 유형: **Defect / Lacuna / Normal / Spoke / Spot**
    """)
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("총 샘플 수", f"{len(df):,}명")
    c2.metric("홍채 패턴 변수", f"{len(iris_cols)}개")
    c3.metric("건강 지표 변수", f"{len(health_cols_clean)}개")
    c4.metric("평균 연령", f"{df['age'].mean():.1f}세")

    st.subheader("원본 데이터")
    display_df = df.copy()
    display_df.columns = [PATTERN_LABELS.get(c, HEALTH_LABELS.get(c, c)) for c in display_df.columns]
    st.dataframe(display_df, use_container_width=True, height=400)

    st.subheader("기초 통계량")
    numeric_df = df[iris_cols + health_cols_clean].select_dtypes(include='number')
    desc = numeric_df.describe().T
    desc.index = [PATTERN_LABELS.get(i, HEALTH_LABELS.get(i, i)) for i in desc.index]
    st.dataframe(desc.style.format("{:.2f}"), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
elif page == "상관관계 분석":
    st.title("상관관계 분석")

    col1, col2 = st.columns([1, 3])
    with col1:
        corr_method = st.selectbox("상관계수 방법", ["pearson", "spearman", "kendall"])
        show_annot = st.checkbox("수치 표시", value=False)
        min_corr = st.slider("최소 |상관계수| 필터", 0.0, 1.0, 0.0, 0.05)

    numeric_df = df[iris_cols + health_cols_clean].select_dtypes(include='number')
    corr = numeric_df.corr(method=corr_method)

    if min_corr > 0:
        mask_val = corr.abs() < min_corr
        corr_display = corr.where(~mask_val, other=np.nan)
    else:
        corr_display = corr

    corr_display.index = [PATTERN_LABELS.get(i, HEALTH_LABELS.get(i, i)) for i in corr_display.index]
    corr_display.columns = [PATTERN_LABELS.get(c, HEALTH_LABELS.get(c, c)) for c in corr_display.columns]

    with col2:
        fig = px.imshow(
            corr_display,
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1,
            text_auto=".2f" if show_annot else False,
            aspect="auto",
            title=f"{corr_method.capitalize()} 상관계수 히트맵",
        )
        fig.update_layout(height=700)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("홍채 패턴 ↔ 건강 지표 상관관계 순위")
    iris_health_corr = numeric_df[iris_cols].corrwith(
        numeric_df[health_cols_clean], method=corr_method
    ).dropna().sort_values(key=abs, ascending=False)

    top_n = st.slider("상위 N개 표시", 5, 30, 15)
    top_corr = iris_health_corr.head(top_n)
    top_corr.index = [PATTERN_LABELS.get(i, HEALTH_LABELS.get(i, i)) for i in top_corr.index]

    fig2 = px.bar(
        x=top_corr.values,
        y=top_corr.index,
        orientation='h',
        color=top_corr.values,
        color_continuous_scale="RdBu_r",
        range_color=[-1, 1],
        title="홍채 패턴-건강 지표 상관계수 (절댓값 기준 정렬)",
        labels={"x": "상관계수", "y": "변수"},
    )
    fig2.update_layout(yaxis={'categoryorder': 'total ascending'}, height=500)
    st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
elif page == "t-검정":
    st.title("t-검정 (Two-Sample T-Test)")
    st.markdown("두 그룹 간 평균 차이가 통계적으로 유의미한지 검정합니다.")

    tab1, tab2 = st.tabs(["신장(Kidney) 분석", "뇌/스트레스(Brain) 분석"])

    kidney_df, brain_df = load_ttest_data()

    with tab1:
        st.subheader("신장 — 홍채 패턴 유무에 따른 혈액 지표 비교")
        test_pairs = [
            ("정상 eGFR", "패턴 존재 eGFR", "normal_egfr", "pattern_egfr", "eGFR (신사구체여과율)"),
            ("정상 크레아티닌", "패턴 존재 크레아티닌", "normal_creatinine", "pattern_creatinine", "크레아티닌"),
        ]
        for label1, label2, col1, col2, ylabel in test_pairs:
            d1 = kidney_df[col1].dropna().tolist()
            d2 = kidney_df[col2].dropna().tolist()
            if not d1 or not d2:
                continue
            stat, pval = stats.ttest_ind(d1, d2, equal_var=False)

            st.markdown(f"**{ylabel}**")
            m1, m2, m3 = st.columns(3)
            m1.metric(f"{label1} 평균", f"{np.mean(d1):.2f}")
            m2.metric(f"{label2} 평균", f"{np.mean(d2):.2f}")
            sig = "✅ 유의미 (p<0.05)" if pval < 0.05 else "❌ 유의미하지 않음 (p≥0.05)"
            m3.metric("p-value", f"{pval:.4f}", delta=sig, delta_color="off")

            fig = go.Figure()
            fig.add_trace(go.Box(y=d1, name=label1, marker_color='royalblue'))
            fig.add_trace(go.Box(y=d2, name=label2, marker_color='tomato'))
            fig.update_layout(title=f"{ylabel} 박스플롯", yaxis_title=ylabel, height=350)
            st.plotly_chart(fig, use_container_width=True)
            st.divider()

    with tab2:
        st.subheader("뇌/스트레스 — 홍채 방사형(Spoke) 패턴 유무에 따른 스트레스 비교")
        d1 = brain_df['spoke_no_stress'].dropna().tolist()
        d2 = brain_df['spoke_yes_stress'].dropna().tolist()

        n = min(len(d1), len(d2))
        import random
        random.seed(42)
        d1_s = random.sample(d1, n) if len(d1) > n else d1
        d2_s = random.sample(d2, n) if len(d2) > n else d2

        stat, pval = stats.ttest_rel(d1_s, d2_s)

        m1, m2, m3 = st.columns(3)
        m1.metric("Spoke 패턴 없음 평균", f"{np.mean(d1_s):.2f}")
        m2.metric("Spoke 패턴 있음 평균", f"{np.mean(d2_s):.2f}")
        sig = "✅ 유의미 (p<0.05)" if pval < 0.05 else "❌ 유의미하지 않음 (p≥0.05)"
        m3.metric("p-value", f"{pval:.4f}", delta=sig, delta_color="off")

        st.info(f"t-statistic: {stat:.3f} | p-value: {pval:.4f}")

        fig = go.Figure()
        fig.add_trace(go.Box(y=d1_s, name="Spoke 패턴 없음", marker_color='royalblue'))
        fig.add_trace(go.Box(y=d2_s, name="Spoke 패턴 있음", marker_color='tomato'))
        fig.update_layout(title="스트레스 점수 박스플롯 (Spoke 패턴 유무)", yaxis_title="스트레스 값", height=400)
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("해석"):
            if pval < 0.05:
                st.write("p-value가 0.05 미만으로, 뇌 홍채 방사형 패턴 유무에 따라 스트레스 지표에 **통계적으로 유의미한 차이**가 있습니다.")
            else:
                st.write("p-value가 0.05 이상으로, 두 집단 간 스트레스 지표 차이는 **통계적으로 유의미하지 않습니다**.")


# ══════════════════════════════════════════════════════════════════════════════
elif page == "ANOVA":
    st.title("일원분산분석 (One-Way ANOVA)")
    st.markdown("홍채 패턴 그룹 간 건강 지표 평균 차이를 검정합니다.")

    numeric_df = df[iris_cols + health_cols_clean].select_dtypes(include='number')

    col1, col2 = st.columns(2)
    with col1:
        pattern_col = st.selectbox(
            "홍채 패턴 변수 (그룹 기준)",
            iris_cols,
            format_func=lambda x: PATTERN_LABELS.get(x, x),
        )
    with col2:
        health_col = st.selectbox(
            "건강 지표 변수",
            health_cols_clean,
            format_func=lambda x: HEALTH_LABELS.get(x, x),
        )

    # 패턴 변수를 0/1 기준으로 두 그룹 분리
    sub = df[[pattern_col, health_col]].dropna()
    median_val = sub[pattern_col].median()
    sub['group'] = sub[pattern_col].apply(lambda x: f"{PATTERN_LABELS.get(pattern_col, pattern_col)} 높음" if x > median_val else f"{PATTERN_LABELS.get(pattern_col, pattern_col)} 낮음")

    groups = [g[health_col].values for _, g in sub.groupby('group')]
    if len(groups) >= 2:
        f_stat, p_val = stats.f_oneway(*groups)

        m1, m2, m3 = st.columns(3)
        m1.metric("F-statistic", f"{f_stat:.3f}")
        m2.metric("p-value", f"{p_val:.4f}")
        sig = "✅ 유의미 (p<0.05)" if p_val < 0.05 else "❌ 유의미하지 않음 (p≥0.05)"
        m3.metric("결론", sig)

        fig = px.box(
            sub, x='group', y=health_col, color='group',
            title=f"{PATTERN_LABELS.get(pattern_col, pattern_col)} 수준별 {HEALTH_LABELS.get(health_col, health_col)} 분포",
            labels={health_col: HEALTH_LABELS.get(health_col, health_col), 'group': '그룹'},
            color_discrete_sequence=['royalblue', 'tomato'],
        )
        fig.update_layout(height=450, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("그룹별 기술통계")
        desc = sub.groupby('group')[health_col].describe()
        st.dataframe(desc.style.format("{:.2f}"), use_container_width=True)
    else:
        st.warning("그룹을 충분히 나눌 수 없습니다.")


# ══════════════════════════════════════════════════════════════════════════════
elif page == "산점도 탐색":
    st.title("산점도 탐색")
    st.markdown("홍채 패턴 변수와 건강 지표 간의 산점도를 탐색합니다.")

    col1, col2, col3 = st.columns(3)
    with col1:
        x_col = st.selectbox(
            "X축 (홍채 패턴)",
            iris_cols,
            format_func=lambda x: PATTERN_LABELS.get(x, x),
        )
    with col2:
        y_col = st.selectbox(
            "Y축 (건강 지표)",
            health_cols_clean,
            format_func=lambda x: HEALTH_LABELS.get(x, x),
            index=min(5, len(health_cols_clean) - 1),
        )
    with col3:
        color_col = st.selectbox(
            "색상 구분 (선택)",
            ["없음"] + health_cols_clean,
            format_func=lambda x: "없음" if x == "없음" else HEALTH_LABELS.get(x, x),
        )

    sub = df[[x_col, y_col] + ([color_col] if color_col != "없음" else [])].dropna()

    fig = px.scatter(
        sub,
        x=x_col, y=y_col,
        color=color_col if color_col != "없음" else None,
        trendline="ols",
        labels={
            x_col: PATTERN_LABELS.get(x_col, x_col),
            y_col: HEALTH_LABELS.get(y_col, y_col),
        },
        title=f"{PATTERN_LABELS.get(x_col, x_col)} vs {HEALTH_LABELS.get(y_col, y_col)}",
        opacity=0.7,
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

    r, p = stats.pearsonr(sub[x_col], sub[y_col])
    c1, c2, c3 = st.columns(3)
    c1.metric("피어슨 상관계수 (r)", f"{r:.3f}")
    c2.metric("p-value", f"{p:.4f}")
    c3.metric("샘플 수", f"{len(sub):,}개")


# ══════════════════════════════════════════════════════════════════════════════
elif page == "홍채 진단":
    st.title("👁 홍채 사진 진단")
    st.markdown("""
    홍채 사진을 업로드하면 AI가 **뇌 · 신장 · 간 · 폐** 영역의 패턴을 분석합니다.
    패턴 유형: **결함(Defect) / 공백(Lacuna) / 정상(Normal) / 방사형(Spoke) / 점(Spot)**
    """)
    st.divider()

    tab_upload, tab_path = st.tabs(["파일 선택", "경로 직접 입력"])

    pil_img = None
    with tab_upload:
        uploaded = st.file_uploader("홍채 사진 업로드 (PNG / JPG)", type=["png", "jpg", "jpeg"], key="file_uploader")
        if uploaded is not None:
            try:
                uploaded.seek(0)
                pil_img = PILImage.open(uploaded).convert("RGB")
            except Exception as e:
                st.error(f"이미지를 열 수 없습니다: {e}")

    with tab_path:
        file_path = st.text_input("이미지 파일 경로를 입력하세요", placeholder="/Users/username/Desktop/iris.png")
        if file_path and os.path.isfile(file_path):
            try:
                pil_img = PILImage.open(file_path).convert("RGB")
                st.success("파일 로드 성공!")
            except Exception as e:
                st.error(f"이미지를 열 수 없습니다: {e}")
        elif file_path:
            st.warning("파일을 찾을 수 없습니다. 경로를 확인해주세요.")

    if pil_img is not None:
        col_img, col_info = st.columns([1, 2])
        with col_img:
            st.image(pil_img, caption="분석할 이미지", use_container_width=True)
        with col_info:
            st.markdown(f"""
            **원본 크기:** {pil_img.width} × {pil_img.height} px
            분석 시 640×480으로 리사이즈됩니다.
            """)
            st.info("처음 실행 시 AI 모델 로딩에 1~2분 소요됩니다.")

        if st.button("진단 시작", type="primary"):
            with st.spinner("AI 분석 중..."):
                try:
                    diag_results, organ_display = run_iris_diagnosis(pil_img)
                    st.session_state["diag_results"] = diag_results
                    st.session_state["diag_organ_display"] = organ_display
                    st.success("분석 완료!")
                except ValueError as ve:
                    st.error(str(ve))
                except Exception as ex:
                    st.error(f"분석 중 오류 발생: {ex}")

    if "diag_results" in st.session_state:
        diag_results = st.session_state["diag_results"]
        organ_display = st.session_state["diag_organ_display"]

        st.divider()
        st.subheader("장기별 홍채 패턴 분석 결과")

        PATTERN_KO = ['결함', '공백', '정상', '방사형', '점']
        ORGAN_KO = {'brain': '뇌', 'kidney': '신장', 'liver': '간', 'lung': '폐'}
        ORGAN_COLOR = {'brain': '#4C78A8', 'kidney': '#F58518', 'liver': '#54A24B', 'lung': '#E45756'}

        tabs = st.tabs([ORGAN_KO[o] for o in ['brain', 'kidney', 'liver', 'lung']])

        for tab, organ in zip(tabs, ['brain', 'kidney', 'liver', 'lung']):
            with tab:
                c1, c2 = st.columns([1, 2])
                with c1:
                    org_img = organ_display.get(organ)
                    if org_img is not None:
                        st.image(org_img, caption=f"{ORGAN_KO[organ]} 영역", use_container_width=True)
                with c2:
                    scores = diag_results[organ]
                    fig = go.Figure(go.Bar(
                        x=PATTERN_KO,
                        y=scores,
                        marker_color=ORGAN_COLOR[organ],
                        text=[f"{s:.1f}%" for s in scores],
                        textposition='auto',
                    ))
                    fig.update_layout(
                        title=f"{ORGAN_KO[organ]} 패턴 분석",
                        yaxis_title="확률 (%)",
                        yaxis=dict(range=[0, 105]),
                        height=320,
                        margin=dict(t=40, b=20),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                dominant = int(np.argmax(scores))
                st.info(f"주요 패턴: **{PATTERN_KO[dominant]}** ({scores[dominant]:.1f}%)")
