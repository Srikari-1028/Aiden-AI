import textwrap
from pypdf import PdfReader
from docx import Document

# 1. Function to split long text (The one that was missing)
def chunk_text(text, max_chars=10000):
    """Splits long documents into manageable pieces for the agents."""
    return textwrap.wrap(text, max_chars, break_long_words=False, replace_whitespace=False)

# 2. Function to clean AI response
def clean_json_response(raw_text):
    """Removes 'TERMINATE' and markdown code blocks from the AI's response."""
    clean_text = raw_text.replace("TERMINATE", "").strip()
    if "```json" in clean_text:
        clean_text = clean_text.split("```json")[1].split("```")[0].strip()
    elif "```" in clean_text:
        clean_text = clean_text.split("```")[1].split("```")[0].strip()
    return clean_text

# 3. Function to extract text from files
def extract_text_from_file(uploaded_file):
    """Detects file type and extracts text accordingly."""
    file_type = uploaded_file.name.split('.')[-1].lower()
    
    if file_type == 'pdf':
        reader = PdfReader(uploaded_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    
    elif file_type == 'docx':
        doc = Document(uploaded_file)
        return "\n".join([para.text for para in doc.paragraphs])
    
    else: # Assume .txt
        return str(uploaded_file.read(), "utf-8")