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
import json
from pathlib import Path

# Page Config
st.set_page_config(page_title="RAG Evaluation", layout="wide")
st.title("RAG System Evaluation")
st.markdown("**RAG Quality Metrics** - Performance analysis using RAGAS")

current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent.parent
RAGAS_RESULTS_PATH = project_root / 'data' / 'evaluation_results.csv'
CONFIDENT_RESULTS_PATH = project_root / 'data' / 'confident_evaluation_results.csv'
GOLDEN_DATASET_PATH = project_root / 'data' / 'golden_dataset.json'

def _normalize_confident_df(raw):
    df = raw.copy()
    renames = {
        'question': 'user_input',
        'actual_output': 'response',
        'expected_output': 'reference',
        'answerrelevancy': 'answer_relevancy',
        'contextualprecision': 'context_precision',
        'contextualrecall': 'context_recall',
    }
    for old, new in renames.items():
        if old in df.columns:
            df[new] = df[old]
    if 'faithfulness' in df.columns and 'hallucination_rate' not in df.columns:
        df['hallucination_rate'] = 1.0 - df['faithfulness']
    return df

@st.cache_data
def load_evaluation_results(_cache_key_ragas, _cache_key_confident):
    ragas_df = None
    if RAGAS_RESULTS_PATH.exists():
        try:
            ragas_df = pd.read_csv(RAGAS_RESULTS_PATH)
        except Exception:
            pass
    confident_df = None
    if CONFIDENT_RESULTS_PATH.exists():
        try:
            raw = pd.read_csv(CONFIDENT_RESULTS_PATH)
            confident_df = _normalize_confident_df(raw)
        except Exception:
            pass
    return ragas_df, confident_df

if st.button("Reload results from disk", help="Use after running evaluate --all to see all questions"):
    load_evaluation_results.clear()
    st.rerun()

_cache_ragas = RAGAS_RESULTS_PATH.stat().st_mtime if RAGAS_RESULTS_PATH.exists() else 0
_cache_confident = CONFIDENT_RESULTS_PATH.stat().st_mtime if CONFIDENT_RESULTS_PATH.exists() else 0
ragas_df, confident_df = load_evaluation_results(_cache_ragas, _cache_confident)

sources = []
if ragas_df is not None and not ragas_df.empty:
    sources.append(("RAGAS", ragas_df))
if confident_df is not None and not confident_df.empty:
    sources.append(("Confident AI", confident_df))

if not sources:
    st.warning("No evaluation results found.")
    st.info("**To generate results:**\n1. RAGAS: `python -m src.evaluation.evaluate --all`\n2. Confident AI: `python -m src.evaluation.evaluate_confident --all`")
    st.stop()

source_labels = [s[0] for s in sources]
selected_source = st.radio("Results source", source_labels, horizontal=True)
df = next(d for label, d in sources if label == selected_source)

metric_labels = {
    'faithfulness': 'Faithfulness',
    'answer_relevancy': 'Answer Relevancy',
    'context_precision': 'Context Precision',
    'context_recall': 'Context Recall',
    'hallucination_rate': 'Hallucination Rate',
}
available_metrics = [m for m in metric_labels.keys() if m in df.columns]

if len(df) == 1:
    st.caption(f"Showing 1 evaluated question. Run with `--all` to evaluate all questions.")
st.caption("After re-running evaluation, click **Reload results from disk** to refresh.")

st.divider()
st.subheader("Overall Performance Summary")

avg_faithfulness = df['faithfulness'].mean() if 'faithfulness' in df.columns else 0
avg_relevancy = df['answer_relevancy'].mean() if 'answer_relevancy' in df.columns else 0
avg_precision = df['context_precision'].mean() if 'context_precision' in df.columns else 0
avg_recall = df['context_recall'].mean() if 'context_recall' in df.columns else 0
avg_hallucination = df['hallucination_rate'].mean() if 'hallucination_rate' in df.columns else 0

cols = st.columns(5)
with cols[0]:
    st.metric("Faithfulness", f"{avg_faithfulness:.3f}", help="Measures if the answer is grounded in the retrieved context (higher = less hallucination)")
with cols[1]:
    st.metric("Answer Relevancy", f"{avg_relevancy:.3f}", help="Measures how relevant the answer is to the question")
with cols[2]:
    st.metric("Context Precision", f"{avg_precision:.3f}", help="Measures how many retrieved chunks are relevant to the question")
with cols[3]:
    st.metric("Context Recall", f"{avg_recall:.3f}", help="Measures how much of the ground truth is covered by retrieved context")
with cols[4]:
    st.metric("Hallucination Rate", f"{avg_hallucination:.3f}", help="Percentage of answers that contain unsupported claims (lower is better)")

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
    st.markdown("**Context Recall Distribution**")
    fig4, ax4 = plt.subplots(figsize=(8, 4))
    if 'context_recall' in df.columns:
        sns.histplot(df['context_recall'], bins=15, kde=True, color='purple', ax=ax4)
        ax4.axvline(avg_recall, color='red', linestyle='--', label=f'Mean ({avg_recall:.3f})')
        ax4.set_xlabel("Context Recall Score")
        ax4.set_ylabel("Frequency")
        ax4.set_title("Distribution of Context Recall Scores")
        ax4.legend()
        st.pyplot(fig4)

chart_col5 = st.columns(1)[0]

with chart_col5:
    st.markdown("**Hallucination Rate Distribution**")
    fig5, ax5 = plt.subplots(figsize=(8, 4))
    if 'hallucination_rate' in df.columns:
        sns.histplot(df['hallucination_rate'], bins=15, kde=True, color='orange', ax=ax5)
        ax5.axvline(avg_hallucination, color='red', linestyle='--', label=f'Mean ({avg_hallucination:.3f})')
        ax5.set_xlabel("Hallucination Rate")
        ax5.set_ylabel("Frequency")
        ax5.set_title("Distribution of Hallucination Rates")
        ax5.legend()
        st.pyplot(fig5)

st.divider()
st.subheader("Metric Analysis")

analysis_metric_labels = {
    'faithfulness': 'Faithfulness',
    'answer_relevancy': 'Answer Relevancy',
    'context_precision': 'Context Precision',
    'context_recall': 'Context Recall',
    'hallucination_rate': 'Hallucination Rate',
}

available_analysis_metrics = [m for m in analysis_metric_labels.keys() if m in df.columns]
if available_analysis_metrics:
    selected_analysis_metric = st.selectbox(
        "Select metric for distribution breakdown:",
        options=available_analysis_metrics,
        format_func=lambda x: analysis_metric_labels[x],
        index=0,
    )

    s = df[selected_analysis_metric].dropna()
    total = len(s)

    col1, col2, col3, col4 = st.columns(4)

    if total > 0:
        if selected_analysis_metric == 'hallucination_rate':
            perfect = (s == 0.0).sum()
            low = ((s > 0.0) & (s <= 0.2)).sum()
            moderate = ((s > 0.2) & (s <= 0.5)).sum()
            high = (s > 0.5).sum()

            with col1:
                st.metric("Perfect (0.0)", f"{perfect} ({perfect/total*100:.1f}%)")
            with col2:
                st.metric("Low (0–0.2]", f"{low} ({low/total*100:.1f}%)")
            with col3:
                st.metric("Moderate (0.2–0.5]", f"{moderate} ({moderate/total*100:.1f}%)")
            with col4:
                st.metric("High (>0.5)", f"{high} ({high/total*100:.1f}%)")
        else:
            perfect = (s >= 0.99).sum()
            high = ((s >= 0.8) & (s < 0.99)).sum()
            moderate = ((s >= 0.5) & (s < 0.8)).sum()
            low = (s < 0.5).sum()

            with col1:
                st.metric("Perfect (≥0.99)", f"{perfect} ({perfect/total*100:.1f}%)")
            with col2:
                st.metric("High (0.8–0.99)", f"{high} ({high/total*100:.1f}%)")
            with col3:
                st.metric("Moderate (0.5–0.8)", f"{moderate} ({moderate/total*100:.1f}%)")
            with col4:
                st.metric("Low (<0.5)", f"{low} ({low/total*100:.1f}%)")
    else:
        st.caption("No values available for this metric.")

st.divider()
st.subheader("Full Results Table")
st.markdown("**Filter Options:**")
filter_cols = st.columns(5)
filter_values = {}
with filter_cols[0]:
    if 'faithfulness' in df.columns:
        filter_values['faithfulness'] = st.slider("Min Faithfulness", 0.0, 1.0, 0.0, 0.01)
with filter_cols[1]:
    if 'answer_relevancy' in df.columns:
        filter_values['answer_relevancy'] = st.slider("Min Answer Relevancy", 0.0, 1.0, 0.0, 0.01)
with filter_cols[2]:
    if 'context_precision' in df.columns:
        filter_values['context_precision'] = st.slider("Min Context Precision", 0.0, 1.0, 0.0, 0.01)
with filter_cols[3]:
    if 'context_recall' in df.columns:
        filter_values['context_recall'] = st.slider("Min Context Recall", 0.0, 1.0, 0.0, 0.01)
with filter_cols[4]:
    if 'hallucination_rate' in df.columns:
        filter_values['hallucination_rate'] = st.slider("Max Hallucination Rate", 0.0, 1.0, 1.0, 0.01)

filtered_df = df.copy()
for metric, min_value in filter_values.items():
    if metric in df.columns:
        if metric == 'hallucination_rate':
            # For hallucination rate, filter by max (lower is better)
            filtered_df = filtered_df[filtered_df[metric] <= min_value]
        else:
            # For other metrics, filter by min (higher is better)
            filtered_df = filtered_df[filtered_df[metric] >= min_value]

display_cols = ['user_input', 'faithfulness', 'answer_relevancy', 'context_precision', 'context_recall', 'hallucination_rate']
available_cols = [c for c in display_cols if c in filtered_df.columns]

gradient_cols = [c for c in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall'] if c in available_cols]

st.dataframe(
    filtered_df[available_cols].style.background_gradient(subset=gradient_cols, cmap='RdYlGn'),
    use_container_width=True,
    height=400
)

st.caption(f"Showing {len(filtered_df)} of {len(df)} total evaluation cases")

if len(filtered_df) > 0:
    st.divider()
    st.markdown("**View detailed results**")
    
    row_options = [f"Row {i+1}: {row['user_input'][:60]}..." if len(str(row['user_input'])) > 60 else f"Row {i+1}: {row['user_input']}" 
                   for i, (_, row) in enumerate(filtered_df.iterrows())]
    
    selected_row_display = st.selectbox(
        "Select a result to view details:",
        options=range(len(filtered_df)),
        format_func=lambda x: row_options[x] if x < len(row_options) else f"Row {x+1}",
        key="selected_row_idx"
    )
    
    if selected_row_display is not None and selected_row_display < len(filtered_df):
        st.divider()
        st.subheader("Detailed view")
        actual_idx = filtered_df.index[selected_row_display]
        row = df.loc[actual_idx]
        
        st.markdown(f"**Question:** {row['user_input']}")
        st.markdown("**Metrics:**")
        metric_cols = st.columns(len(available_metrics))
        for i, metric in enumerate(available_metrics):
            if metric in row:
                with metric_cols[i]:
                    value = row[metric]
                    st.metric(metric_labels[metric], f"{value:.3f}")
        
        st.markdown("**Generated answer**")
        st.text_area("Answer", row['response'], height=200, disabled=True, label_visibility="collapsed", key=f"detailed_answer_{selected_row_display}")
        
        st.markdown("**Ground truth**")
        st.text_area("Ground truth", row['reference'], height=150, disabled=True, label_visibility="collapsed", key=f"detailed_truth_{selected_row_display}")

        st.markdown("**Retrieval context**")
        contexts = []
        if 'retrieval_contexts' in row and pd.notna(row.get('retrieval_contexts')):
            raw = row['retrieval_contexts']
            if isinstance(raw, str):
                try:
                    contexts = json.loads(raw)
                except json.JSONDecodeError:
                    contexts = []
            elif isinstance(raw, list):
                contexts = raw
        if contexts:
            for i, ctx in enumerate(contexts, 1):
                preview = str(ctx).strip()[:80] + ("..." if len(str(ctx)) > 80 else "")
                with st.expander(f"Chunk {i}: {preview}", expanded=False):
                    st.text_area("Content", str(ctx), height=180, disabled=True, label_visibility="collapsed", key=f"retrieval_ctx_{selected_row_display}_{i}")
        else:
            st.caption("No retrieval context for this row. Re-run Confident AI evaluation to include it.")
