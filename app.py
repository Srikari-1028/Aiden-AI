import streamlit as st
import asyncio
import json
from utils import chunk_text, clean_json_response, extract_text_from_file
from agents import run_analysis_workflow 

# --- PAGE CONFIG ---
st.set_page_config(page_title="Agentic PMO Dashboard", layout="wide")
st.title("🚀 Multi-Agent Document Intelligence")

# --- SIDEBAR ---
with st.sidebar:
    st.header("⚙️ Configuration")
    model_choice = st.selectbox("Intelligence Engine", [
        "openai/gpt-4o-mini", "openai/gpt-4o", "anthropic/claude-3.5-sonnet", "google/gemini-flash-1.5-free"
    ])
    max_out_tokens = st.slider("Max Tokens per Agent", 500, 4000, 1500)
    st.success("API Key loaded from .env")

# --- MAIN LAYOUT ---
input_col, output_col = st.columns([1, 1])

with input_col:
    st.subheader("📝 Input Document")
    uploaded_file = st.file_uploader("Upload a project document (PDF, DOCX, TXT)", type=['pdf', 'docx', 'txt'])
    
    if uploaded_file is not None:
        try:
            doc_input = extract_text_from_file(uploaded_file)
            st.success(f"✅ Loaded: {uploaded_file.name}")
            with st.expander("📄 View Preview"):
                st.text(doc_input[:1000] + "...")
        except Exception as e:
            st.error(f"Error reading file: {e}")
            doc_input = ""
    else:
        doc_input = st.text_area("Or paste unstructured text here:", height=300)
    
    analyze_btn = st.button("Start Agent Coordination", use_container_width=True)

with output_col:
    st.subheader("🧠 Agent Intelligence")
    
    if analyze_btn:
        if not doc_input:
            st.error("Please provide a document.")
        else:
            with st.spinner("Agents are collaborating..."):
                try:
                    chunks = chunk_text(doc_input)
                    # Run logic (API Key is handled inside agent.py)
                    full_history = asyncio.run(run_analysis_workflow(chunks[0], model_choice, max_out_tokens))
                    
                    tab1, tab2, tab3, tab4 = st.tabs(["Coordination", "Summary", "Actions", "Final JSON"])
                    
                    with tab1:
                        for msg in full_history:
                            with st.chat_message(msg['agent']):
                                st.write(msg['content'])
                    
                    final_raw = clean_json_response(full_history[-1]['content'])
                    
                    try:
                        data = json.loads(final_raw)
                        with tab2:
                            st.info(data.get("summary", "No summary found."))
                        with tab3:
                            st.table(data.get("action_items", []))
                        with tab4:
                            st.json(data)
                            st.download_button("Download JSON Result", json.dumps(data, indent=2), "analysis.json")
                    except:
                        with tab4:
                            st.warning("Could not parse JSON. Showing raw text:")
                            st.code(final_raw)

                except Exception as e:
                    st.error(f"Workflow Error: {str(e)}")
    else:
        st.info("Upload a file or paste text, then click 'Start'.")