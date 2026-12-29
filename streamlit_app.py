import sys
import subprocess

# =========================================================
# AUTOMATICALLY INSTALL PLOTLY IF NOT INSTALLED
# =========================================================

try:
    import plotly.express as px
except ImportError:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "plotly"]
    )
    import plotly.express as px


# =========================================================
# IMPORT LIBRARIES
# =========================================================

import streamlit as st
import requests
import time
from datetime import datetime


# =========================================================
# CONFIGURATION
# =========================================================

API_URL = "http://127.0.0.1:8000/predict"
HEALTH_URL = "http://127.0.0.1:8000/"


st.set_page_config(
    page_title="Iris AI Vision",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# SESSION STATE
# =========================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "prediction_count" not in st.session_state:
    st.session_state.prediction_count = 0

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "last_image" not in st.session_state:
    st.session_state.last_image = None


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    /* =========================
       GLOBAL BACKGROUND
    ========================= */

    .stApp {
        background:
        radial-gradient(
            circle at top left,
            rgba(0, 255, 170, 0.08),
            transparent 30%
        ),
        radial-gradient(
            circle at bottom right,
            rgba(0, 180, 255, 0.08),
            transparent 30%
        ),
        #050807;

        color: #E8FFF5;
    }


    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }


    /* =========================
       TEXT
    ========================= */

    h1, h2, h3 {
        color: #39FF9A !important;
    }

    p, label, span, div {
        color: #D7FBE9;
    }


    /* =========================
       HERO
    ========================= */

    .hero {

        background:
        linear-gradient(
            135deg,
            rgba(10, 30, 22, 0.95),
            rgba(3, 15, 12, 0.98)
        );

        border: 1px solid rgba(57, 255, 154, 0.35);

        border-radius: 25px;

        padding: 35px;

        box-shadow:
        0 0 40px rgba(57, 255, 154, 0.08);

        margin-bottom: 25px;
    }


    .hero-title {

        font-size: 48px;

        font-weight: 800;

        color: #39FF9A;

        letter-spacing: 2px;

        text-align: center;
    }


    .hero-subtitle {

        text-align: center;

        font-size: 18px;

        color: #A7EFD0;
    }


    .hero-tech {

        text-align: center;

        color: #65CFFF;

        font-size: 14px;

        margin-top: 10px;
    }


    /* =========================
       DIVIDER
    ========================= */

    .color-line {

        height: 4px;

        border-radius: 20px;

        background:
        linear-gradient(
            90deg,
            #39FF9A,
            #00E5FF,
            #A855F7,
            #39FF9A
        );

        margin: 25px 0;
    }


    /* =========================
       METRIC CARDS
    ========================= */

    .metric-card {

        background: #0A1511;

        border: 1px solid rgba(57, 255, 154, 0.25);

        border-radius: 18px;

        padding: 22px;

        text-align: center;

        min-height: 120px;

        box-shadow:
        0 0 25px rgba(57, 255, 154, 0.05);
    }


    .metric-icon {

        font-size: 28px;
    }


    .metric-title {

        color: #88BFA8;

        font-size: 14px;
    }


    .metric-value {

        color: #39FF9A;

        font-size: 25px;

        font-weight: bold;
    }


    /* =========================
       GLASS CARD
    ========================= */

    .glass-card {

        background: rgba(8, 20, 15, 0.9);

        border: 1px solid rgba(57, 255, 154, 0.25);

        border-radius: 20px;

        padding: 25px;

        margin-top: 15px;

        box-shadow:
        0 0 30px rgba(0, 0, 0, 0.4);
    }


    /* =========================
       BUTTONS
    ========================= */

    .stButton > button {

        width: 100%;

        background:
        linear-gradient(
            90deg,
            #16A66A,
            #39FF9A
        );

        color: #00150B !important;

        font-weight: 800;

        border: none;

        border-radius: 12px;

        padding: 12px;

        transition: 0.3s;
    }


    .stButton > button:hover {

        transform: translateY(-2px);

        box-shadow:
        0 0 25px rgba(57, 255, 154, 0.45);
    }


    /* =========================
       FILE UPLOADER
    ========================= */

    [data-testid="stFileUploader"] {

        background: #0A1511;

        border: 1px dashed #39FF9A;

        border-radius: 15px;

        padding: 15px;
    }


    /* =========================
       SIDEBAR
    ========================= */

    [data-testid="stSidebar"] {

        background:
        linear-gradient(
            180deg,
            #030806,
            #08140F
        );

        border-right: 1px solid #1E5C43;
    }


    /* =========================
       RESULT
    ========================= */

    .result-normal {

        background: rgba(57, 255, 154, 0.08);

        border: 2px solid #39FF9A;

        border-radius: 20px;

        padding: 30px;

        text-align: center;
    }


    .result-abnormal {

        background: rgba(255, 70, 70, 0.08);

        border: 2px solid #FF5555;

        border-radius: 20px;

        padding: 30px;

        text-align: center;
    }


    .result-title {

        font-size: 38px;

        font-weight: 800;
    }


    /* =========================
       CHART CARD
    ========================= */

    .chart-card {

        background: rgba(8, 20, 15, 0.9);

        border: 1px solid rgba(57, 255, 154, 0.25);

        border-radius: 20px;

        padding: 20px;

        margin-top: 20px;

        box-shadow:
        0 0 30px rgba(0, 0, 0, 0.35);
    }


    /* =========================
       CHATBOT
    ========================= */

    .doctor-card {

        background: #08140F;

        border: 1px solid #245B43;

        border-radius: 20px;

        padding: 25px;

        text-align: center;
    }


    .doctor-icon {

        font-size: 70px;
    }


    .chat-message {

        background: #0D2118;

        border-left: 4px solid #39FF9A;

        padding: 20px;

        border-radius: 12px;

        line-height: 1.7;
    }


    /* =========================
       HISTORY
    ========================= */

    .history-item {

        background: #0A1511;

        border: 1px solid #1D4635;

        padding: 15px;

        border-radius: 12px;

        margin-bottom: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 👁️ IRIS AI VISION")

    st.markdown("---")

    st.markdown("### 🧠 AI Pipeline")

    st.markdown(
        """
        🖼️ Image Acquisition  
        ↓  
        🔬 GLCM Feature Extraction  
        ↓  
        📊 Feature Scaling  
        ↓  
        🤖 SVM Classification  
        ↓  
        📊 Normal / Abnormal Chart  
        ↓  
        📋 Disease Prediction  
        ↓  
        👨‍⚕️ AI Health Assistant
        """
    )

    st.markdown("---")

    st.markdown("### 📊 Prediction Statistics")

    st.metric(
        "Total Predictions",
        st.session_state.prediction_count
    )

    st.markdown("---")

    st.markdown("### 🔌 API Status")

    try:

        health_response = requests.get(
            HEALTH_URL,
            timeout=3
        )

        if health_response.status_code == 200:

            st.success("🟢 FastAPI Online")

        else:

            st.error("🔴 API Error")

    except:

        st.error("🔴 FastAPI Offline")

    st.markdown("---")

    st.info(
        "This system provides AI-assisted image classification. "
        "For medical concerns, consult a qualified eye specialist."
    )


# =========================================================
# HERO HEADER
# =========================================================

st.markdown(
    """
    <div class="hero">

        <div style="text-align:center;font-size:80px;">
            👁️
        </div>

        <div class="hero-title">
            IRIS AI VISION
        </div>

        <div class="hero-subtitle">
            Intelligent Iris Image Analysis & Disease Screening
        </div>

        <div class="hero-tech">
            GLCM Texture Analysis • SVM Classification • FastAPI • AI Health Assistant
        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# TOP METRICS
# =========================================================

col1, col2, col3 = st.columns(3)


with col1:

    st.markdown(
        """
        <div class="metric-card">

        <div class="metric-icon">🌡️</div>

        <div class="metric-title">
        System Temperature
        </div>

        <div class="metric-value">
        25°C
        </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with col2:

    st.markdown(
        f"""
        <div class="metric-card">

        <div class="metric-icon">📊</div>

        <div class="metric-title">
        Predictions Made
        </div>

        <div class="metric-value">
        {st.session_state.prediction_count}
        </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with col3:

    st.markdown(
        """
        <div class="metric-card">

        <div class="metric-icon">🤖</div>

        <div class="metric-title">
        AI Engine
        </div>

        <div class="metric-value">
        SVM Active
        </div>

        </div>
        """,
        unsafe_allow_html=True
    )


st.markdown(
    '<div class="color-line"></div>',
    unsafe_allow_html=True
)


# =========================================================
# IMAGE INPUT
# =========================================================

st.markdown("## 📸 Iris Image Acquisition")

st.write(
    "Upload an iris image from your device or use your camera to capture an image."
)


input_col1, input_col2 = st.columns(2)


with input_col1:

    st.markdown("### 📁 Upload Image")

    uploaded_file = st.file_uploader(
        "Choose an iris image",
        type=["jpg", "jpeg", "png"],
        key="upload_image"
    )


with input_col2:

    st.markdown("### 📷 Take a Photo")

    camera_file = st.camera_input(
        "Capture iris image",
        key="camera_image"
    )


# =========================================================
# SELECT IMAGE
# =========================================================

selected_file = None


if uploaded_file is not None:

    selected_file = uploaded_file

elif camera_file is not None:

    selected_file = camera_file


# =========================================================
# IMAGE PREVIEW
# =========================================================

if selected_file is not None:

    st.markdown(
        '<div class="color-line"></div>',
        unsafe_allow_html=True
    )

    st.markdown("## 🔍 Image Preview")


    preview_col1, preview_col2 = st.columns([1, 1])


    with preview_col1:

        st.image(
            selected_file,
            caption="Selected Iris Image",
            use_container_width=True
        )


    with preview_col2:

        st.markdown(
            """
            <div class="glass-card">

            <h3>🔬 AI Analysis Ready</h3>

            <p>
            Your iris image is ready to be analyzed by
            the AI classification pipeline.
            </p>

            <p>
            GLCM → Scaling → SVM → Prediction
            </p>

            </div>
            """,
            unsafe_allow_html=True
        )


    # =====================================================
    # PREDICTION BUTTON
    # =====================================================

    if st.button(
        "🔬 START AI PREDICTION",
        use_container_width=True
    ):

        processing_placeholder = st.empty()


        processing_placeholder.markdown(
            """
            <div style="
            text-align:center;
            padding:30px;
            ">

            <div style="
            margin:auto;
            width:80px;
            height:80px;
            border:8px solid #183D2C;
            border-top:8px solid #39FF9A;
            border-radius:50%;
            animation:spin 1s linear infinite;
            ">
            </div>

            <h3 style="color:#39FF9A;">
            AI is analyzing the iris...
            </h3>

            <p>
            Extracting GLCM features and running SVM classification
            </p>

            </div>

            <style>

            @keyframes spin {

            0% {
            transform: rotate(0deg);
            }

            100% {
            transform: rotate(360deg);
            }

            }

            </style>
            """,
            unsafe_allow_html=True
        )


        try:

            files = {

                "file": (

                    selected_file.name,

                    selected_file.getvalue(),

                    selected_file.type

                )

            }


            response = requests.post(

                API_URL,

                files=files,

                timeout=60

            )


            time.sleep(2)

            processing_placeholder.empty()


            if response.status_code == 200:

                result = response.json()


                if result.get("success"):

                    prediction = result.get(
                        "prediction",
                        "Unknown"
                    )


                    confidence = result.get(
                        "confidence",
                        0
                    )


                    # =============================================
                    # UPDATE COUNTER
                    # =============================================

                    st.session_state.prediction_count += 1


                    # =============================================
                    # SAVE HISTORY
                    # =============================================

                    history_record = {

                        "time": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),

                        "prediction": prediction,

                        "confidence": confidence

                    }


                    st.session_state.prediction_history.insert(
                        0,
                        history_record
                    )


                    # =============================================
                    # SAVE RESULT
                    # =============================================

                    st.session_state.last_result = result

                    st.session_state.last_image = (
                        selected_file.getvalue()
                    )


                    # =============================================
                    # RESULT
                    # =============================================

                    st.markdown(
                        '<div class="color-line"></div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        "## 🧬 AI Prediction Result"
                    )


                    if prediction == "Normal":

                        st.markdown(
                            f"""
                            <div class="result-normal">

                            <div class="result-title">
                            🟢 NORMAL
                            </div>

                            <h3>
                            Confidence: {confidence}%
                            </h3>

                            <p>
                            The AI model classified the provided
                            iris image as Normal.
                            </p>

                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    else:

                        st.markdown(
                            f"""
                            <div class="result-abnormal">

                            <div class="result-title">
                            🔴 ABNORMAL
                            </div>

                            <h3>
                            Confidence: {confidence}%
                            </h3>

                            <p>
                            The AI model detected an Abnormal
                            classification. Please consult a qualified
                            specialist for proper medical evaluation.
                            </p>

                            </div>
                            """,
                            unsafe_allow_html=True
                        )


                    # =================================================
                    # NEW FEATURE:
                    # NORMAL vs ABNORMAL CHART
                    # =================================================

                    st.markdown(
                        '<div class="color-line"></div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        "## 📊 Normal vs Abnormal Result Chart"
                    )

                    st.write(
                        "The chart represents the SVM classification "
                        "confidence for the Normal and Abnormal classes."
                    )


                    # -------------------------------------------------
                    # GET PROBABILITIES FROM FASTAPI
                    # -------------------------------------------------

                    probabilities = result.get(
                        "probabilities",
                        None
                    )


                    # -------------------------------------------------
                    # IF FASTAPI RETURNS PROBABILITIES
                    # -------------------------------------------------

                    if probabilities is not None:

                        normal_probability = float(
                            probabilities.get(
                                "Normal",
                                0
                            )
                        )

                        abnormal_probability = float(
                            probabilities.get(
                                "Abnormal",
                                0
                            )
                        )


                    # -------------------------------------------------
                    # BACKWARD COMPATIBILITY
                    #
                    # Your current FastAPI only returns confidence.
                    # Therefore, if probabilities are not available,
                    # the predicted class receives the confidence
                    # and the other class receives the remaining value.
                    # -------------------------------------------------

                    else:

                        confidence_value = float(
                            confidence
                        )

                        remaining_value = (
                            100.0 -
                            confidence_value
                        )


                        if prediction == "Normal":

                            normal_probability = (
                                confidence_value
                            )

                            abnormal_probability = (
                                remaining_value
                            )

                        else:

                            normal_probability = (
                                remaining_value
                            )

                            abnormal_probability = (
                                confidence_value
                            )


                    # -------------------------------------------------
                    # CREATE DATAFRAME
                    # -------------------------------------------------

                    chart_data = {

                        "Class": [
                            "Normal",
                            "Abnormal"
                        ],

                        "Confidence": [
                            normal_probability,
                            abnormal_probability
                        ]

                    }


                    # -------------------------------------------------
                    # PLOTLY BAR CHART
                    # -------------------------------------------------

                    fig = px.bar(

                        chart_data,

                        x="Class",

                        y="Confidence",

                        text="Confidence",

                        title="Iris Classification Result",

                        range_y=[0, 100]

                    )


                    fig.update_traces(

                        texttemplate="%{text:.2f}%",

                        textposition="outside"

                    )


                    fig.update_layout(

                        xaxis_title="Classification",

                        yaxis_title="Confidence (%)",

                        title_x=0.5,

                        height=450,

                        paper_bgcolor="rgba(0,0,0,0)",

                        plot_bgcolor="rgba(0,0,0,0)",

                        font=dict(
                            color="#D7FBE9"
                        ),

                        xaxis=dict(
                            tickfont=dict(
                                color="#D7FBE9"
                            )
                        ),

                        yaxis=dict(
                            tickfont=dict(
                                color="#D7FBE9"
                            )
                        )

                    )


                    # -------------------------------------------------
                    # DISPLAY CHART
                    # -------------------------------------------------

                    st.markdown(
                        '<div class="chart-card">',
                        unsafe_allow_html=True
                    )


                    st.plotly_chart(

                        fig,

                        use_container_width=True

                    )


                    st.markdown(
                        '</div>',
                        unsafe_allow_html=True
                    )


                    # -------------------------------------------------
                    # FINAL CLASSIFICATION SUMMARY
                    # -------------------------------------------------

                    st.markdown(
                        f"""
                        <div class="glass-card">

                        <h3>📋 Classification Summary</h3>

                        <p>
                        <b>Normal:</b>
                        {normal_probability:.2f}%
                        </p>

                        <p>
                        <b>Abnormal:</b>
                        {abnormal_probability:.2f}%
                        </p>

                        <p>
                        <b>Final Result:</b>
                        {prediction}
                        </p>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )


                    # =================================================
                    # VOICE RESULT
                    # =================================================

                    st.markdown(
                        "### 🔊 Listen to AI Prediction"
                    )


                    voice_text = (
                        f"The iris analysis result is "
                        f"{prediction}. "
                        f"The confidence is "
                        f"{confidence} percent."
                    )


                    import json

                    safe_voice_text = json.dumps(
                        voice_text
                    )


                    voice_html = f"""

                    <script>

                    function speakPrediction() {{

                        let text = {safe_voice_text};

                        let speech =
                        new SpeechSynthesisUtterance(text);

                        speech.rate = 0.9;

                        speech.pitch = 1;

                        window.speechSynthesis.speak(speech);

                    }}

                    </script>


                    <button
                    onclick="speakPrediction()"
                    style="

                    background:#39FF9A;

                    color:#00150B;

                    border:none;

                    border-radius:10px;

                    padding:12px 25px;

                    font-weight:bold;

                    cursor:pointer;

                    ">

                    🔊 Hear Prediction

                    </button>

                    """


                    st.components.v1.html(
                        voice_html,
                        height=70
                    )


                else:

                    st.error(
                        result.get(
                            "message",
                            "Prediction failed."
                        )
                    )


            else:

                st.error(
                    f"FastAPI returned error: "
                    f"{response.status_code}"
                )


        except requests.exceptions.ConnectionError:

            processing_placeholder.empty()

            st.error(
                "❌ Cannot connect to FastAPI. "
                "Please make sure app.py is running."
            )


        except Exception as e:

            processing_placeholder.empty()

            st.error(
                f"❌ Error: {str(e)}"
            )


# =========================================================
# AI HEALTH ASSISTANT
# =========================================================

if st.session_state.last_result is not None:

    result = st.session_state.last_result


    prediction = result.get(
        "prediction",
        "Unknown"
    )


    confidence = result.get(
        "confidence",
        0
    )


    st.markdown(
        '<div class="color-line"></div>',
        unsafe_allow_html=True
    )


    st.markdown(
        "## 👨‍⚕️ AI Health Assistant"
    )


    chatbot_col1, chatbot_col2 = st.columns(
        [1, 3]
    )


    with chatbot_col1:

        st.markdown(
            """
            <div class="doctor-card">

            <div class="doctor-icon">
            👨‍⚕️
            </div>

            <h3>
            AI Health Assistant
            </h3>

            <p>
            Your AI-powered health guidance assistant
            </p>

            </div>
            """,
            unsafe_allow_html=True
        )


    with chatbot_col2:

        if prediction == "Normal":

            feedback = """

### 🟢 AI Feedback

Your iris image was classified as Normal by the model.

### 🥗 General Health Suggestions

- Eat a balanced diet containing leafy green vegetables.
- Include foods rich in vitamin A, C, and E.
- Stay hydrated.
- Maintain good sleep habits.

### ⚠️ Important


This AI system provides image classification assistance.

"""

        else:

            feedback = """

### 🔴 AI Feedback

The AI model classified the iris image as Abnormal.
.

### 👨‍⚕️ What You Should Do

- Arrange an examination with a qualified Doctor.
- Follow the treatment or medication advice given by your doctor.
- Do not self-medicate .
- Maintain a balanced diet and stay hydrated.

### 🥗 General Nutrition

A balanced diet with vegetables, fruits, leafy greens,
and adequate hydration can support overall health.

### 🚫 Avoid

- Smoking.
- Using someone else's medication.

### ⚠️ Seek Medical Attention

This AI system is a screening and educational tool.

"""


        st.markdown(
            f"""
            <div class="chat-message">

            {feedback}

            </div>
            """,
            unsafe_allow_html=True
        )


        # =====================================================
        # CHATBOT VOICE
        # =====================================================

        st.markdown(
            "### 🔊 Listen to AI Health Feedback"
        )


        voice_feedback = (
            feedback
            .replace("#", "")
            .replace("*", "")
        )


        import json

        safe_feedback = json.dumps(
            voice_feedback
        )


        voice_chat_html = f"""

        <script>

        function speakFeedback() {{

            let text = {safe_feedback};

            let speech =
            new SpeechSynthesisUtterance(text);

            speech.rate = 0.85;

            speech.pitch = 1;

            window.speechSynthesis.speak(speech);

        }}

        </script>


        <button
        onclick="speakFeedback()"
        style="

        background:#00C896;

        color:#00150B;

        border:none;

        border-radius:10px;

        padding:12px 25px;

        font-weight:bold;

        cursor:pointer;

        ">

        🔊 Hear AI Health Feedback

        </button>

        """


        st.components.v1.html(
            voice_chat_html,
            height=70
        )


# =========================================================
# PREDICTION HISTORY
# =========================================================

st.markdown(
    '<div class="color-line"></div>',
    unsafe_allow_html=True
)


st.markdown(
    "## 📜 Prediction History"
)


if len(
    st.session_state.prediction_history
) == 0:

    st.info(
        "No predictions have been made yet."
    )

else:

    for item in st.session_state.prediction_history:

        if item["prediction"] == "Normal":

            icon = "🟢"

        else:

            icon = "🔴"


        st.markdown(
            f"""
            <div class="history-item">

            <b>
            {icon} {item["prediction"]}
            </b>

            &nbsp;&nbsp; | &nbsp;&nbsp;

            Confidence:
            <b>{item["confidence"]}%</b>

            &nbsp;&nbsp; | &nbsp;&nbsp;

            Time:
            {item["time"]}

            </div>
            """,
            unsafe_allow_html=True
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    '<div class="color-line"></div>',
    unsafe_allow_html=True
)


st.markdown(
    """
    <div style="
    text-align:center;
    padding:20px;
    color:#6FA98C;
    ">

    👁️ <b>IRIS AI VISION</b>

    <br>

    AI-Assisted Iris Image Classification System

    <br><br>

    GLCM • SVM • FastAPI • Plotly • Streamlit • AI Health Assistant

    </div>
    """,
    unsafe_allow_html=True
)
#python -m streamlit run streamlit_app.py --server.port 8503