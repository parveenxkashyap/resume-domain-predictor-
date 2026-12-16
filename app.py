from functools import lru_cache
from pathlib import Path
import pickle
import re

import docx
import PyPDF2
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def load_artifacts(base_dir: Path = BASE_DIR):
    """Lazily load trained classifier, TF-IDF vectorizer, and label encoder."""
    required = ("clf.pkl", "tfidf.pkl", "encoder.pkl")
    missing = [name for name in required if not (base_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifact(s): {', '.join(missing)}. Train/export them from notebook.ipynb first."
        )
    with open(base_dir / "clf.pkl", "rb") as f:
        svc_model = pickle.load(f)
    with open(base_dir / "tfidf.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open(base_dir / "encoder.pkl", "rb") as f:
        le = pickle.load(f)
    return svc_model, tfidf, le


def cleanResume(txt: str) -> str:
    """Normalize resume text by removing URLs, social markers, punctuation, and extra whitespace."""
    clean_text = re.sub(r"http\S+\s", " ", txt)
    clean_text = re.sub(r"RT|cc", " ", clean_text)
    clean_text = re.sub(r"#\S+\s", " ", clean_text)
    clean_text = re.sub(r"@\S+", " ", clean_text)
    clean_text = re.sub(
        r"[%s]" % re.escape(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""),
        " ",
        clean_text,
    )
    clean_text = re.sub(r"[^\x00-\x7f]", " ", clean_text)
    clean_text = re.sub(r"\s+", " ", clean_text)
    return clean_text.strip()


def extract_text_from_pdf(file) -> str:
    pdf_reader = PyPDF2.PdfReader(file)
    return "".join((page.extract_text() or "") for page in pdf_reader.pages)


def extract_text_from_docx(file) -> str:
    doc = docx.Document(file)
    return "\n".join(paragraph.text for paragraph in doc.paragraphs)


def extract_text_from_txt(file) -> str:
    """Read raw bytes once so UTF-8 -> Latin-1 fallback does not read from EOF."""
    raw = file.read()
    if isinstance(raw, str):
        return raw
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def handle_file_upload(uploaded_file) -> str:
    file_extension = uploaded_file.name.split(".")[-1].lower()
    if file_extension == "pdf":
        return extract_text_from_pdf(uploaded_file)
    if file_extension == "docx":
        return extract_text_from_docx(uploaded_file)
    if file_extension == "txt":
        return extract_text_from_txt(uploaded_file)
    raise ValueError("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")


def pred(input_resume: str, artifacts=None) -> str:
    svc_model, tfidf, le = artifacts if artifacts is not None else load_artifacts()
    cleaned_text = cleanResume(input_resume)
    vectorized_text = tfidf.transform([cleaned_text]).toarray()
    predicted_category = svc_model.predict(vectorized_text)
    predicted_category_name = le.inverse_transform(predicted_category)
    return predicted_category_name[0]


def main() -> None:
    st.set_page_config(page_title="Resume Category Prediction", page_icon="📄", layout="wide")
    st.title("Resume Category Prediction App")
    st.markdown("Upload a resume in PDF, TXT, or DOCX format and get the predicted job category.")

    uploaded_file = st.file_uploader("Upload a Resume", type=["pdf", "docx", "txt"])

    if uploaded_file is not None:
        try:
            resume_text = handle_file_upload(uploaded_file)
            if not resume_text.strip():
                st.warning("No readable text was found in the uploaded file.")
                return

            st.success("Successfully extracted text from the uploaded resume.")
            if st.checkbox("Show extracted text", False):
                st.text_area("Extracted Resume Text", resume_text, height=300)

            st.subheader("Predicted Category")
            category = pred(resume_text)
            st.write(f"The predicted category of the uploaded resume is: **{category}**")
        except Exception as exc:
            st.error(f"Error processing the file: {exc}")


if __name__ == "__main__":
    main()
