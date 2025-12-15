import streamlit as st
import torch
from transformers import pipeline
import tempfile
import os

LOCAL_MODEL_PATH = "./wav2vec2-khmer-asr"

st.set_page_config(
    page_title="Khmer ASR Demo",
    page_icon="🎙️",
    layout="centered"
)

@st.cache_resource(show_spinner="Loading model...")
def load_asr_pipeline():
    try:
        pipe = pipeline(
            "automatic-speech-recognition",
            model=LOCAL_MODEL_PATH,
            device=0 if torch.cuda.is_available() else -1
        )
        return pipe
    except Exception as e:
        st.error("Could not load model")
        st.error(e)
        return None

st.title("Khmer Speech to Text")
st.text("Choose how you want to provide audio.")

asr = load_asr_pipeline()

if asr:

    choice = st.radio(
        "Audio input method",
        ["Record audio", "Upload audio file"]
    )

    audio_bytes = None

    if choice == "Record audio":
        audio_file = st.audio_input("Click to record audio")
        if audio_file:
            audio_bytes = audio_file.getvalue()
            st.audio(audio_bytes)

    elif choice == "Upload audio file":
        uploaded = st.file_uploader("Upload WAV or MP3", type=["wav", "mp3"])
        if uploaded:
            audio_bytes = uploaded.read()
            st.audio(audio_bytes)

    if audio_bytes:
        if st.button("Transcribe"):
            with st.spinner("Transcribing..."):
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                        tmp.write(audio_bytes)
                        tmp_path = tmp.name

                    result = asr(tmp_path)
                    text = result["text"]

                    st.subheader("Transcription")
                    st.success("Complete")
                    st.write(text)

                except Exception as e:
                    st.error(e)

                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)

    st.caption(f"Model: {LOCAL_MODEL_PATH}   Running on: {'GPU' if torch.cuda.is_available() else 'CPU'}")

else:
    st.error("Model failed to load.")
