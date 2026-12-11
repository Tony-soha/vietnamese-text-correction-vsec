import streamlit as st
from interactive_spell_checker import GPUSpellChecker, MODEL_DIR

st.set_page_config(
    page_title="Chương trình sửa lỗi chính tả tiếng Việt",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    .stTextArea textarea {
        background-color: #262730;
        color: #fafafa;
        border: 1px solid #363945;
        border-radius: 8px;
    }
    .stButton > button {
        background-color: #161920;
        color: #fafafa;
        border: 1px solid #363945;
        border-radius: 8px;
        padding: 0.45rem 1.1rem;
    }
    .stButton > button:hover {
        border-color: #6c7280;
        color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_checker(model_dir: str) -> GPUSpellChecker:
    return GPUSpellChecker(model_dir)


st.title("Chương trình sửa lỗi văn bản tiếng Việt")

input_text = st.text_area(
    "Nhập đầu vào:",
    height=150,
    placeholder="",
)

if st.button("Correct"):
    text = input_text.strip()
    if text:
        checker = load_checker(MODEL_DIR)
        lines = input_text.splitlines()
        outputs = []
        for line in lines:
            if line.strip():
                outputs.append(checker.detect_and_correct(line.strip(), num_beams=5)["corrected"])
            else:
                outputs.append("")
        st.write("\n".join(outputs))