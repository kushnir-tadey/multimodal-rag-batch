import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Page Config
st.set_page_config(page_title="RAG Evaluation", layout="wide")
st.title("📊 RAG System Evaluation")
st.markdown("**RAG Quality Metrics** - Performance analysis using RAGAS")

# --- Paths ---
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent.parent
RESULTS_PATH = project_root / 'data' / 'evaluation_results.csv'
GOLDEN_DATASET_PATH = project_root / 'data' / 'golden_dataset.json'

# --- Load Data ---
@st.cache_data
def load_evaluation_results():
    if not RESULTS_PATH.exists():
        return None
    try:
        df = pd.read_csv(RESULTS_PATH)
        return df
    except Exception as e:
        st.error(f"Error loading results: {e}")
        return None

df = load_evaluation_results()

if df is None or df.empty:
    st.warning(f"No evaluation results found at `{RESULTS_PATH}`")
    st.info("**To generate evaluation results:**\n1. Run `python -m src.evaluation.generate_dataset` to create a golden dataset\n2. Run `python -m src.evaluation.evaluate` to compute RAGAS metrics")
    st.stop()

# --- Summary Metrics ---
st.divider()
st.subheader("Overall Performance Summary")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    avg_faithfulness = df['faithfulness'].mean() if 'faithfulness' in df.columns else 0
    st.metric("Faithfulness", f"{avg_faithfulness:.3f}", help="Measures if the answer is grounded in the retrieved context (higher = less hallucination)")

with col2:
    avg_relevancy = df['answer_relevancy'].mean() if 'answer_relevancy' in df.columns else 0
    st.metric("Answer Relevancy", f"{avg_relevancy:.3f}", help="Measures how relevant the answer is to the question")

with col3:
    avg_precision = df['context_precision'].mean() if 'context_precision' in df.columns else 0
    st.metric("Context Precision", f"{avg_precision:.3f}", help="Measures how many retrieved chunks are relevant to the question")

with col4:
    avg_recall = df['context_recall'].mean() if 'context_recall' in df.columns else 0
    st.metric("Context Recall", f"{avg_recall:.3f}", help="Measures how much of the ground truth is covered by retrieved context")

with col5:
    avg_hallucination = df['hallucination_rate'].mean() if 'hallucination_rate' in df.columns else 0
    st.metric("Hallucination Rate", f"{avg_hallucination:.3f}", help="Percentage of answers that contain unsupported claims (lower is better)")

# --- Distribution Charts ---
st.divider()
st.subheader("Metric Distributions")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("**Faithfulness Distribution**")
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    if 'faithfulness' in df.columns:
        sns.histplot(df['faithfulness'], bins=15, kde=True, color='skyblue', ax=ax1)
        ax1.axvline(avg_faithfulness, color='red', linestyle='--', label=f'Mean ({avg_faithfulness:.3f})')
        ax1.set_xlabel("Faithfulness Score")
        ax1.set_ylabel("Frequency")
        ax1.set_title("Distribution of Faithfulness Scores")
        ax1.legend()
        st.pyplot(fig1)

with chart_col2:
    st.markdown("**Answer Relevancy Distribution**")
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    if 'answer_relevancy' in df.columns:
        sns.histplot(df['answer_relevancy'], bins=15, kde=True, color='salmon', ax=ax2)
        ax2.axvline(avg_relevancy, color='red', linestyle='--', label=f'Mean ({avg_relevancy:.3f})')
        ax2.set_xlabel("Answer Relevancy Score")
        ax2.set_ylabel("Frequency")
        ax2.set_title("Distribution of Answer Relevancy Scores")
        ax2.legend()
        st.pyplot(fig2)

chart_col3, chart_col4 = st.columns(2)

with chart_col3:
    st.markdown("**Context Precision Distribution**")
    fig3, ax3 = plt.subplots(figsize=(8, 4))
    if 'context_precision' in df.columns:
        sns.histplot(df['context_precision'], bins=15, kde=True, color='lightgreen', ax=ax3)
        ax3.axvline(avg_precision, color='red', linestyle='--', label=f'Mean ({avg_precision:.3f})')
        ax3.set_xlabel("Context Precision Score")
        ax3.set_ylabel("Frequency")
        ax3.set_title("Distribution of Context Precision Scores")
        ax3.legend()
        st.pyplot(fig3)

with chart_col4:
    st.markdown("**Hallucination Rate Distribution**")
    fig4, ax4 = plt.subplots(figsize=(8, 4))
    if 'hallucination_rate' in df.columns:
        sns.histplot(df['hallucination_rate'], bins=15, kde=True, color='orange', ax=ax4)
        ax4.axvline(avg_hallucination, color='red', linestyle='--', label=f'Mean ({avg_hallucination:.3f})')
        ax4.set_xlabel("Hallucination Rate")
        ax4.set_ylabel("Frequency")
        ax4.set_title("Distribution of Hallucination Rates")
        ax4.legend()
        st.pyplot(fig4)

# --- Qualitative Examples ---
st.divider()
st.subheader("Qualitative Examples")

# Find best and worst examples
if 'faithfulness' in df.columns:
    best_idx = df['faithfulness'].idxmax()
    worst_idx = df['faithfulness'].idxmin()
    
    tab1, tab2 = st.tabs(["Best Example (Highest Faithfulness)", "Worst Example (Lowest Faithfulness)"])
    
    with tab1:
        st.markdown(f"**Question:** {df.loc[best_idx, 'user_input']}")
        st.markdown(f"**Faithfulness:** {df.loc[best_idx, 'faithfulness']:.3f} | **Answer Relevancy:** {df.loc[best_idx, 'answer_relevancy']:.3f}")
        st.markdown("**Generated Answer:**")
        st.text_area("", df.loc[best_idx, 'response'], height=150, disabled=True, label_visibility="collapsed")
        st.markdown("**Ground Truth:**")
        st.text_area("", df.loc[best_idx, 'reference'], height=100, disabled=True, label_visibility="collapsed")
    
    with tab2:
        st.markdown(f"**Question:** {df.loc[worst_idx, 'user_input']}")
        st.markdown(f"**Faithfulness:** {df.loc[worst_idx, 'faithfulness']:.3f} | **Answer Relevancy:** {df.loc[worst_idx, 'answer_relevancy']:.3f}")
        st.markdown("**Generated Answer:**")
        st.text_area("", df.loc[worst_idx, 'response'], height=150, disabled=True, label_visibility="collapsed")
        st.markdown("**Ground Truth:**")
        st.text_area("", df.loc[worst_idx, 'reference'], height=100, disabled=True, label_visibility="collapsed")

# --- Full Results Table ---
st.divider()
st.subheader("Full Results Table")

# Allow filtering
st.markdown("**Filter Options:**")
filter_col1, filter_col2 = st.columns(2)
with filter_col1:
    min_faithfulness = st.slider("Min Faithfulness", 0.0, 1.0, 0.0, 0.1)
with filter_col2:
    min_relevancy = st.slider("Min Answer Relevancy", 0.0, 1.0, 0.0, 0.1)

filtered_df = df[
    (df['faithfulness'] >= min_faithfulness) & 
    (df['answer_relevancy'] >= min_relevancy)
]

# Display table with key columns
display_cols = ['user_input', 'faithfulness', 'answer_relevancy', 'context_precision', 'context_recall', 'hallucination_rate']
available_cols = [c for c in display_cols if c in filtered_df.columns]

st.dataframe(
    filtered_df[available_cols].style.background_gradient(subset=['faithfulness', 'answer_relevancy'], cmap='RdYlGn'),
    use_container_width=True,
    height=400
)

st.caption(f"Showing {len(filtered_df)} of {len(df)} total evaluation cases")
