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
st.title("📊 RAG System Evaluation")
st.markdown("**RAG Quality Metrics** - Performance analysis using RAGAS")

# --- Paths ---
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent.parent
RESULTS_PATH = project_root / 'data' / 'evaluation_results.csv'
GOLDEN_DATASET_PATH = project_root / 'data' / 'golden_dataset.json'

# --- Load Data ---
# Cache key includes file mtime so we reload when CSV is updated after re-running eval
@st.cache_data
def load_evaluation_results(_cache_key):
    if not RESULTS_PATH.exists():
        return None
    try:
        df = pd.read_csv(RESULTS_PATH)
        return df
    except Exception as e:
        st.error(f"Error loading results: {e}")
        return None

# Reload button: clear cache and rerun so we pick up the latest CSV
if st.button("🔄 Reload results from disk", help="Use after running evaluate --all to see all questions"):
    load_evaluation_results.clear()
    st.rerun()

_results_mtime = RESULTS_PATH.stat().st_mtime if RESULTS_PATH.exists() else 0
df = load_evaluation_results(_results_mtime)

if df is None or df.empty:
    st.warning(f"No evaluation results found at `{RESULTS_PATH}`")
    st.info("**To generate evaluation results:**\n1. Run `python -m src.evaluation.generate_dataset` to create a golden dataset\n2. Run `python -m src.evaluation.evaluate --all` to compute RAGAS metrics on all questions (omit `--all` for 1 question only)")
    st.stop()

if len(df) == 1:
    st.caption(f"Showing 1 evaluated question. Run `python -m src.evaluation.evaluate --all` from the project root to evaluate all questions.")
st.caption("After running evaluate --all, click **Reload results from disk** above (or restart the Streamlit app) to see all questions.")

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

chart_col5, _ = st.columns(2)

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

# --- Qualitative Examples ---
st.divider()
st.subheader("Qualitative Examples")

# Metric selector for best/worst examples
available_metrics = []
metric_labels = {
    'faithfulness': 'Faithfulness',
    'answer_relevancy': 'Answer Relevancy',
    'context_precision': 'Context Precision',
    'context_recall': 'Context Recall',
    'hallucination_rate': 'Hallucination Rate'
}

for metric_key in metric_labels.keys():
    if metric_key in df.columns:
        available_metrics.append(metric_key)

if available_metrics:
    selected_metric = st.selectbox(
        "Select metric for best/worst examples:",
        options=available_metrics,
        format_func=lambda x: metric_labels[x],
        index=0 if 'faithfulness' in available_metrics else 0
    )
    
    # Find best and worst examples based on selected metric
    # Handle ties by sorting by other metrics (composite score)
    def find_best_worst(metric, is_best=True):
        """Find best or worst example, handling ties by considering other metrics"""
        if metric == 'hallucination_rate':
            # For hallucination_rate, lower is better
            if is_best:
                target_value = df[metric].min()
                tied_rows = df[df[metric] == target_value].copy()
                # Among ties, prefer higher values for other metrics (except hallucination_rate)
                # Sort by other metrics in descending order
                other_metrics = [m for m in available_metrics if m != metric]
                if other_metrics:
                    tied_rows = tied_rows.sort_values(by=other_metrics, ascending=False)
            else:
                target_value = df[metric].max()
                tied_rows = df[df[metric] == target_value].copy()
                # Among ties, prefer lower values for other metrics
                other_metrics = [m for m in available_metrics if m != metric]
                if other_metrics:
                    tied_rows = tied_rows.sort_values(by=other_metrics, ascending=True)
        else:
            # For other metrics, higher is better
            if is_best:
                target_value = df[metric].max()
                tied_rows = df[df[metric] == target_value].copy()
                # Among ties, prefer higher values for other metrics, then lower hallucination_rate
                sort_cols = []
                sort_ascending = []
                # Add other metrics (higher is better)
                other_metrics = [m for m in available_metrics if m != metric and m != 'hallucination_rate']
                sort_cols.extend(other_metrics)
                sort_ascending.extend([False] * len(other_metrics))
                # Add hallucination_rate (lower is better)
                if 'hallucination_rate' in tied_rows.columns:
                    sort_cols.append('hallucination_rate')
                    sort_ascending.append(True)
                if sort_cols:
                    tied_rows = tied_rows.sort_values(by=sort_cols, ascending=sort_ascending)
            else:
                target_value = df[metric].min()
                tied_rows = df[df[metric] == target_value].copy()
                # Among ties, prefer lower values for other metrics, then higher hallucination_rate
                sort_cols = []
                sort_ascending = []
                # Add other metrics (lower is worse)
                other_metrics = [m for m in available_metrics if m != metric and m != 'hallucination_rate']
                sort_cols.extend(other_metrics)
                sort_ascending.extend([True] * len(other_metrics))
                # Add hallucination_rate (higher is worse)
                if 'hallucination_rate' in tied_rows.columns:
                    sort_cols.append('hallucination_rate')
                    sort_ascending.append(False)
                if sort_cols:
                    tied_rows = tied_rows.sort_values(by=sort_cols, ascending=sort_ascending)
        
        # Return the first row after sorting (best overall among ties)
        if len(tied_rows) > 0:
            return tied_rows.index[0]
        else:
            # Fallback (shouldn't happen, but safety check)
            if metric == 'hallucination_rate':
                return df[metric].idxmin() if is_best else df[metric].idxmax()
            else:
                return df[metric].idxmax() if is_best else df[metric].idxmin()
    
    best_idx = find_best_worst(selected_metric, is_best=True)
    worst_idx = find_best_worst(selected_metric, is_best=False)
    
    if selected_metric == 'hallucination_rate':
        tab1_label = f"Best Example (Lowest {metric_labels[selected_metric]})"
        tab2_label = f"Worst Example (Highest {metric_labels[selected_metric]})"
    else:
        tab1_label = f"Best Example (Highest {metric_labels[selected_metric]})"
        tab2_label = f"Worst Example (Lowest {metric_labels[selected_metric]})"
    
    tab1, tab2 = st.tabs([tab1_label, tab2_label])
    
    def format_metrics(row_idx):
        """Format all available metrics for display"""
        metric_strs = []
        for metric in available_metrics:
            if metric in df.columns:
                value = df.loc[row_idx, metric]
                metric_strs.append(f"**{metric_labels[metric]}:** {value:.3f}")
        return " | ".join(metric_strs)
    
    def display_example(row_idx, is_best=True):
        """Display a detailed example with faithfulness analysis."""
        suffix = "best" if is_best else "worst"  # unique keys when best_idx == worst_idx
        row = df.loc[row_idx]
        faithfulness_score = row.get('faithfulness', 0)
        hallucination_rate = row.get('hallucination_rate', 0)
        
        # Display question and metrics
        st.markdown(f"**Question:** {row['user_input']}")
        
        # Metrics in columns for better visibility
        metric_cols = st.columns(len(available_metrics))
        for i, metric in enumerate(available_metrics):
            if metric in row:
                with metric_cols[i]:
                    value = row[metric]
                    # Color code based on metric
                    if metric == 'faithfulness':
                        color = "🟢" if value >= 0.8 else "🟡" if value >= 0.5 else "🔴"
                    elif metric == 'hallucination_rate':
                        color = "🟢" if value <= 0.2 else "🟡" if value <= 0.5 else "🔴"
                    else:
                        color = "🟢" if value >= 0.7 else "🟡" if value >= 0.5 else "🔴"
                    st.metric(metric_labels[metric], f"{value:.3f}", delta=None)
                    st.caption(color)
        
        # Faithfulness interpretation
        if 'faithfulness' in row:
            st.markdown("---")
            if faithfulness_score >= 0.9:
                st.success(f"✅ **Excellent Faithfulness ({faithfulness_score:.1%})**: Answer is well-grounded in retrieved context. Most claims are supported.")
            elif faithfulness_score >= 0.7:
                st.warning(f"⚠️ **Good Faithfulness ({faithfulness_score:.1%})**: Answer is mostly grounded, but some claims may be unsupported.")
            elif faithfulness_score >= 0.5:
                st.warning(f"⚠️ **Moderate Faithfulness ({faithfulness_score:.1%})**: Answer has significant unsupported claims. Review retrieved context.")
            else:
                st.error(f"❌ **Low Faithfulness ({faithfulness_score:.1%})**: Answer contains many unsupported claims. High risk of hallucination.")
            
            # Detailed Faithfulness Breakdown
            breakdown_path = project_root / 'data' / 'faithfulness_breakdowns.json'
            if breakdown_path.exists():
                try:
                    with open(breakdown_path, "r", encoding="utf-8") as f:
                        breakdowns = json.load(f)
                    
                    # Find matching breakdown by question
                    matching_breakdown = None
                    for bd in breakdowns:
                        if bd.get('question') == row['user_input']:
                            matching_breakdown = bd
                            break
                    
                    if matching_breakdown:
                        st.markdown("---")
                        st.markdown("### 🔍 Faithfulness Breakdown")
                        
                        # Show calculation
                        total = matching_breakdown['total_claims']
                        supported = matching_breakdown['supported_claims']
                        calculated_score = matching_breakdown['faithfulness_score']
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total Claims", total)
                        with col2:
                            st.metric("Supported", supported, delta=f"{supported}/{total}")
                        with col3:
                            st.metric("Faithfulness", f"{calculated_score:.3f}")
                        
                        # Show verified claims
                        verified = matching_breakdown['claims_breakdown']['verified']
                        if verified:
                            st.markdown("#### ✅ Supported Claims")
                            for i, claim_data in enumerate(verified, 1):
                                with st.expander(f"Claim {i}: {claim_data['claim'][:70]}{'...' if len(claim_data['claim']) > 70 else ''}", expanded=False):
                                    st.markdown(f"**Claim:** {claim_data['claim']}")
                                    if claim_data['context_index'] >= 0:
                                        st.markdown(f"**Evidence from Context {claim_data['context_index'] + 1}:**")
                                        st.text_area("Evidence", claim_data['evidence'], height=150, disabled=True, label_visibility="collapsed", key=f"evidence_{row_idx}_{i}_{suffix}")
                                    else:
                                        st.info("Evidence: " + claim_data['evidence'])
                        
                        # Show unsupported claims
                        unsupported = matching_breakdown['claims_breakdown']['unsupported']
                        if unsupported:
                            st.markdown("#### ❌ Unsupported Claims")
                            for i, claim_data in enumerate(unsupported, 1):
                                with st.expander(f"Claim {i}: {claim_data['claim'][:70]}{'...' if len(claim_data['claim']) > 70 else ''}", expanded=True):
                                    st.error(f"**Claim:** {claim_data['claim']}")
                                    st.caption(f"**Reason:** {claim_data['evidence']}")
                except Exception as e:
                    st.caption(f"Could not load faithfulness breakdown: {e}")
        
        # Generated Answer
        st.markdown("**Generated Answer:**")
        st.text_area("Answer", row['response'], height=150, disabled=True, label_visibility="collapsed", key=f"answer_{row_idx}_{suffix}")
        
        # Ground Truth
        st.markdown("**Ground Truth (Expected Answer):**")
        st.text_area("Ground truth", row['reference'], height=100, disabled=True, label_visibility="collapsed", key=f"truth_{row_idx}_{suffix}")
        
        # Show retrieved contexts if available
        if 'retrieved_contexts' in row and pd.notna(row['retrieved_contexts']):
            st.markdown("**Retrieved Context (What the model had access to):**")
            contexts = row['retrieved_contexts']
            
            # Try to parse contexts if it's a string representation
            if isinstance(contexts, str):
                try:
                    import ast
                    contexts = ast.literal_eval(contexts)
                except:
                    # If parsing fails, treat as single string
                    contexts = [contexts]
            
            if isinstance(contexts, list) and len(contexts) > 0:
                with st.expander(f"View Retrieved Contexts ({len(contexts)} chunks)", expanded=False):
                    for i, ctx in enumerate(contexts, 1):  # Show all chunks
                        st.markdown(f"**Context Chunk {i}:**")
                        st.text_area("Context", str(ctx), height=200, disabled=True, label_visibility="collapsed", key=f"context_{row_idx}_{i}_{suffix}")
                        if i < len(contexts):
                            st.divider()
            else:
                st.info("Retrieved contexts not available for this example.")
    
    with tab1:
        display_example(best_idx, is_best=True)
    
    with tab2:
        display_example(worst_idx, is_best=False)  # suffix "worst" avoids duplicate keys when only 1 row
    
    # Add Faithfulness Analysis after metrics are defined
    if 'faithfulness' in df.columns and len(available_metrics) > 1:
        st.divider()
        st.markdown("**🔍 Faithfulness Analysis**")
        
        # Faithfulness statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            perfect_count = len(df[df['faithfulness'] == 1.0])
            st.metric("Perfect (1.0)", f"{perfect_count} ({perfect_count/len(df)*100:.1f}%)")
        with col2:
            high_count = len(df[df['faithfulness'] >= 0.8])
            st.metric("High (≥0.8)", f"{high_count} ({high_count/len(df)*100:.1f}%)")
        with col3:
            moderate_count = len(df[(df['faithfulness'] >= 0.5) & (df['faithfulness'] < 0.8)])
            st.metric("Moderate (0.5-0.8)", f"{moderate_count} ({moderate_count/len(df)*100:.1f}%)")
        with col4:
            low_count = len(df[df['faithfulness'] < 0.5])
            st.metric("Low (<0.5)", f"{low_count} ({low_count/len(df)*100:.1f}%)")

# --- Full Results Table ---
st.divider()
st.subheader("Full Results Table")

# Allow filtering by all metrics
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

# Apply filters
filtered_df = df.copy()
for metric, min_value in filter_values.items():
    if metric in df.columns:
        if metric == 'hallucination_rate':
            # For hallucination rate, filter by max (lower is better)
            filtered_df = filtered_df[filtered_df[metric] <= min_value]
        else:
            # For other metrics, filter by min (higher is better)
            filtered_df = filtered_df[filtered_df[metric] >= min_value]

# Display table with key columns
display_cols = ['user_input', 'faithfulness', 'answer_relevancy', 'context_precision', 'context_recall', 'hallucination_rate']
available_cols = [c for c in display_cols if c in filtered_df.columns]

# Metric columns for gradient coloring
gradient_cols = [c for c in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall'] if c in available_cols]

# Display table
st.dataframe(
    filtered_df[available_cols].style.background_gradient(subset=gradient_cols, cmap='RdYlGn'),
    use_container_width=True,
    height=400
)

st.caption(f"Showing {len(filtered_df)} of {len(df)} total evaluation cases")

# Row selection for detailed view
if len(filtered_df) > 0:
    st.divider()
    st.markdown("**📋 View Detailed Results:**")
    
    # Add row numbers to make selection easier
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
        st.subheader("📋 Detailed View")
        
        # Get the actual row index in the original dataframe
        actual_idx = filtered_df.index[selected_row_display]
        row = df.loc[actual_idx]
        
        # Display question
        st.markdown(f"**Question:** {row['user_input']}")
        
        # Display all metrics
        st.markdown("**Metrics:**")
        metric_cols = st.columns(len(available_metrics))
        for i, metric in enumerate(available_metrics):
            if metric in row:
                with metric_cols[i]:
                    value = row[metric]
                    st.metric(metric_labels[metric], f"{value:.3f}")
        
        # Display generated answer
        st.markdown("**Generated Answer:**")
        st.text_area("Answer", row['response'], height=200, disabled=True, label_visibility="collapsed", key=f"detailed_answer_{selected_row_display}")
        
        # Display ground truth
        st.markdown("**Ground Truth:**")
        st.text_area("Ground truth", row['reference'], height=150, disabled=True, label_visibility="collapsed", key=f"detailed_truth_{selected_row_display}")
