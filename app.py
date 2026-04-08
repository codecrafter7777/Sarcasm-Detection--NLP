import streamlit as st
from transformers import pipeline

# Page setup
st.set_page_config(page_title="Sarcasm Detector 2.0", page_icon="😏")

# --- CUSTOM STYLE ---
st.markdown("""
    <style>
    .stTextArea textarea { font-size: 1.1rem; }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin-top: 20px;
    }
    .sarcastic { background-color: #ff4b4b; color: white; }
    .literal { background-color: #28a745; color: white; }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD IRONI/SARCASM MODEL ---
@st.cache_resource
def load_model():
    # 'irony' is the standard scientific term used for sarcasm in this stable model
    return pipeline("text-classification", model="cardiffnlp/twitter-roberta-base-irony")

detector = load_model()

# --- UI ---
st.title("😏 The Sarcasm Scanner")
st.write("Using a RoBERTa Transformer to detect irony and sarcasm.")

user_input = st.text_area("Enter text to analyze:", height=100, placeholder="Example: I love it when my flight gets delayed for 5 hours.")

if st.button("Analyze"):
    if user_input.strip():
        with st.spinner("Analyzing tone..."):
            result = detector(user_input)[0]
            
            # LABEL_0 = Non-Irony (Literal)
            # LABEL_1 = Irony (Sarcastic)
            is_sarcastic = result['label'] == 'LABEL_1'
            score = result['score']
            
            st.divider()
            
            if is_sarcastic:
                st.markdown('<div class="result-box sarcastic">SARCASM DETECTED 😏</div>', unsafe_allow_html=True)
                st.balloons()
            else:
                st.markdown('<div class="result-box literal">LITERAL / NOT SARCASTIC 😐</div>', unsafe_allow_html=True)
            
            st.write(f"**AI Confidence Level:** {score*100:.2f}%")
            st.progress(score)
    else:
        st.warning("Please type something first!")

st.sidebar.markdown("### How it works")
st.sidebar.write("This model looks for 'Semantic Incongruity'—where the sentiment of the words doesn't match the context.")