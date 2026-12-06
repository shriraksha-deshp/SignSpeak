import os
import tempfile
from io import BytesIO

import streamlit as st
import cv2
import numpy as np
from PIL import Image
from gtts import gTTS

from src.inference.gesture_translator import ISLGestureTranslator
from src.inference.dynamic_inference import DynamicInferenceEngine


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="SignSpeak | ISL Translator",
    page_icon="🤟",
    layout="wide"
)


# ==================================================
# SESSION STATE
# ==================================================

if "sentence" not in st.session_state:
    st.session_state.sentence = ""

if "current_letter" not in st.session_state:
    st.session_state.current_letter = ""


# ==================================================
# APPLICATION HEADER
# ==================================================

st.markdown(
    """
    <div style="
        background: linear-gradient(120deg, #102A43, #247BA0);
        padding: 30px;
        border-radius: 18px;
        color: white;
        text-align: center;
    ">
        <h1 style="font-size: 42px; margin-bottom: 8px;">
            🤟 SignSpeak
        </h1>
        <h3>AI-Powered Indian Sign Language Translator</h3>
        <p>
            Bridging communication through Artificial Intelligence,
            Computer Vision and Speech Technology.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")

st.info(
    "Recognize ISL alphabet signs and supported dynamic gestures "
    "and convert text into speech."
)

st.divider()


# ==================================================
# LOAD MODELS
# ==================================================

@st.cache_resource
def load_model():
    return ISLGestureTranslator()


@st.cache_resource
def load_dynamic_model():
    return DynamicInferenceEngine()


try:
    model = load_model()
    st.success("A–Z Recognition Model Loaded Successfully!")

except Exception as e:
    st.error(f"Static model loading failed: {e}")
    st.stop()


# ==================================================
# HELPER: DISPLAY RECOGNITION
# ==================================================

def display_static_result(frame_bgr):

    model.history.clear()

    (
        processed_frame,
        label,
        confidence,
        top3,
        bbox,
        distance
    ) = model.process_frame(frame_bgr.copy())

    st.subheader("Recognition Result")

    if confidence > 0:

        st.success(f"Predicted Sign: {label}")

        st.metric(
            "Confidence",
            f"{confidence * 100:.2f}%"
        )

        # Save recognized alphabet for sentence builder
        if label.startswith("Sign '") and len(label) >= 8:
            letter = label[6]

            if letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                st.session_state.current_letter = letter

        elif len(label) == 1 and label in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            st.session_state.current_letter = label

    else:
        st.warning(label)

    st.image(
        cv2.cvtColor(
            processed_frame,
            cv2.COLOR_BGR2RGB
        ),
        caption="MediaPipe Hand Detection",
        use_container_width=True
    )

    if top3:

        st.subheader("Top Predictions")

        for sign, score in top3:

            st.write(
                f"**{sign}** — {score * 100:.2f}%"
            )

            st.progress(float(score))

    st.write("Hand position:", distance)


# ==================================================
# 1. IMAGE RECOGNITION
# ==================================================

st.header("📷 ISL Image Recognition")

uploaded_file = st.file_uploader(
    "Upload an image of an ISL alphabet sign",
    type=["jpg", "jpeg", "png"],
    key="image_upload"
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            image,
            caption="Uploaded Hand Sign",
            use_container_width=True
        )

    with col2:

        recognize = st.button(
            "Recognize Sign",
            type="primary"
        )

    if recognize:

        try:

            frame_bgr = cv2.cvtColor(
                image_array,
                cv2.COLOR_RGB2BGR
            )

            display_static_result(frame_bgr)

        except Exception as e:

            st.error(f"Image recognition failed: {e}")


# ==================================================
# 2. CAMERA RECOGNITION
# ==================================================

st.divider()

st.header("📹 Live Camera Recognition")

st.write(
    "Capture a hand sign using your camera and recognize it."
)

camera_image = st.camera_input(
    "Show your ISL hand sign"
)

if camera_image is not None:

    image = Image.open(camera_image).convert("RGB")
    image_array = np.array(image)

    if st.button("Recognize Camera Sign"):

        try:

            frame_bgr = cv2.cvtColor(
                image_array,
                cv2.COLOR_RGB2BGR
            )

            display_static_result(frame_bgr)

        except Exception as e:

            st.error(f"Camera recognition failed: {e}")


# ==================================================
# 3. SENTENCE BUILDER
# ==================================================

st.divider()

st.header("📝 Sentence Builder")

st.write(
    "Build sentences using your recognized ISL alphabet signs."
)

col1, col2 = st.columns(2)

with col1:

    if st.button("➕ Add Recognized Letter"):

        if st.session_state.current_letter:

            st.session_state.sentence += (
                st.session_state.current_letter
            )

        else:

            st.warning(
                "Please recognize an alphabet sign first."
            )

with col2:

    if st.button("Add Space"):

        st.session_state.sentence += " "


st.text_area(
    "Your Sentence",
    value=st.session_state.sentence,
    height=100,
    disabled=True
)

st.caption(
    f"Current recognized letter: "
    f"{st.session_state.current_letter or 'None'}"
)

col3, col4 = st.columns(2)

with col3:

    if st.button("🗑️ Clear Sentence"):

        st.session_state.sentence = ""
        st.session_state.current_letter = ""

        st.rerun()

with col4:

    if st.button("⌫ Delete Last Letter"):

        st.session_state.sentence = (
            st.session_state.sentence[:-1]
        )

        st.rerun()


# ==================================================
# 4. TEXT TO SPEECH
# ==================================================

st.divider()

st.header("🔊 Text-to-Speech")

st.write(
    "Convert your created sentence into spoken English."
)

if st.button("🔊 Speak Sentence"):

    if st.session_state.sentence.strip():

        try:

            speech = gTTS(
                text=st.session_state.sentence,
                lang="en"
            )

            audio_buffer = BytesIO()

            speech.write_to_fp(audio_buffer)

            audio_buffer.seek(0)

            st.audio(
                audio_buffer,
                format="audio/mp3"
            )

            st.success(
                "Speech generated successfully!"
            )

        except Exception as e:

            st.error(
                f"Speech generation failed: {e}"
            )

    else:

        st.warning(
            "Please build a sentence first."
        )


# ==================================================
# 5. DYNAMIC ISL WORD RECOGNITION
# ==================================================

st.divider()

st.header("🎥 Dynamic ISL Word Recognition")

st.write(
    "Upload a short video showing an ISL word or phrase."
)

@st.cache_resource
def get_dynamic_model():
    return DynamicInferenceEngine()


try:

    dynamic_model = get_dynamic_model()

    if dynamic_model.is_loaded:

        st.success(
            "Dynamic recognition model loaded successfully!"
        )

        uploaded_video = st.file_uploader(
            "Upload ISL gesture video",
            type=["mp4", "avi", "mov"],
            key="dynamic_video_upload"
        )

        if uploaded_video is not None:

            st.video(uploaded_video)

            if st.button("Recognize Dynamic Sign"):

                video_path = None

                try:

                    suffix = os.path.splitext(
                        uploaded_video.name
                    )[1]

                    if not suffix:
                        suffix = ".mp4"

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=suffix
                    ) as temp_video:

                        temp_video.write(
                            uploaded_video.getvalue()
                        )

                        video_path = temp_video.name

                    with st.spinner(
                        "Analyzing ISL gesture..."
                    ):

                        label, confidence, top3 = (
                            dynamic_model.predict(video_path)
                        )

                    st.subheader("Dynamic Recognition Result")

                    st.success(
                        f"Predicted Sign: {label}"
                    )

                    st.metric(
                        "Confidence",
                        f"{confidence * 100:.2f}%"
                    )

                    st.subheader("Top 3 Predictions")

                    for sign, score in top3:

                        st.write(
                            f"**{sign}** — {score * 100:.2f}%"
                        )

                        st.progress(float(score))

                except Exception as e:

                    st.error(
                        f"Dynamic recognition failed: {e}"
                    )

                finally:

                    if video_path and os.path.exists(video_path):
                        os.unlink(video_path)

    else:

        st.warning(
            f"Dynamic model unavailable: "
            f"{dynamic_model.load_error}"
        )

except Exception as e:

    st.error(
        f"Dynamic model loading failed: {e}"
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px;">
        <h4>🤟 SignSpeak</h4>
        <p>AI-Powered Indian Sign Language Recognition System</p>
        <p>Built with Python | Streamlit | OpenCV | MediaPipe | TensorFlow</p>
    </div>
    """,
    unsafe_allow_html=True
)