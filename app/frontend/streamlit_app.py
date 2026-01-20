import streamlit as st
import requests

API_URL = "http://localhost:8000/transcribe"

st.set_page_config(page_title="Whisper ASR", layout="centered")

st.title("🎙️ Whisper ASR (RU)")
st.write("Загрузите аудиофайл и получите текст")

uploaded_file = st.file_uploader(
    "Аудиофайл",
    type=["wav", "mp3", "flac", "opus"]
)

if uploaded_file is not None:
    st.audio(uploaded_file)

    if st.button("Распознать"):
        with st.spinner("Распознаём..."):
            files = {
                "file": (uploaded_file.name, uploaded_file, uploaded_file.type)
            }
            response = requests.post(API_URL, files=files)

        if response.status_code == 200:
            text = response.json()["text"]
            st.success("Готово")
            st.text_area("Результат", text, height=200)
        else:
            st.error("Ошибка распознавания")
