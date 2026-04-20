"""
Modern Streamlit Web Interface for Automated Answer Grading System
Features: Image upload, real-time processing, detailed analytics, result visualization
"""

import streamlit as st
import tempfile
import os
import sys
import logging
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from difflib import SequenceMatcher

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="📚 Automated Answer Grading",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f7f9fc;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 5px solid #3498db;
    }
    h1 {
        color: #2c3e50;
        border-bottom: 3px solid #3498db;
        padding-bottom: 1rem;
    }
    h2 {
        color: #34495e;
        margin-top: 2rem;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        color: #0c5460;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .result-card {
        background-color: white;
        border: 1px solid #ddd;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Try to import project modules
try:
    # Add parent directory (easyOCR+LTSM root) to path
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, project_root)
    from ocr.easyocr_extraction import extract_text_from_image
    from ocr_text_cleaner import extract_question_answer_pair, clean_ocr_text
    from keyword_scorer import score_answer_by_keywords, extract_keywords
    from gemini_grader import hybrid_grade_answer
    from evaluation.performance_metrics import generate_performance_report
    logger.info("All project modules imported successfully")
    modules_available = True
except ImportError as e:
    logger.error(f"Error importing modules: {e}")
    logger.error(f"sys.path: {sys.path}")
    modules_available = False

# Load Dataset
@st.cache_resource
def parse_answer_list(answer_str):
    """Parse answer if it's stored as a list string, else return as is"""
    try:
        import json
        import ast
        
        answer_str = str(answer_str).strip()
        
        # Try to parse as JSON first
        try:
            parsed = json.loads(answer_str)
            if isinstance(parsed, list):
                # Join all list elements with space, filtering empty ones
                result = ' '.join([str(item).strip() for item in parsed if item and str(item).strip()])
                return result if result else answer_str
            return str(parsed)
        except:
            pass
        
        # Try to parse as Python list using ast.literal_eval
        try:
            parsed = ast.literal_eval(answer_str)
            if isinstance(parsed, list):
                # Join all list elements with space, filtering empty ones
                result = ' '.join([str(item).strip() for item in parsed if item and str(item).strip()])
                return result if result else answer_str
            return str(parsed)
        except:
            pass
        
        # If it looks like a JSON list string but failed parsing, try manual extraction
        if answer_str.startswith('[') and answer_str.endswith(']'):
            # Extract quoted strings from the list
            import re
            # Find all quoted strings
            quoted = re.findall(r'"([^"]*)"', answer_str)
            if quoted:
                result = ' '.join([item.strip() for item in quoted if item.strip()])
                return result if result else answer_str
        
        # Return as is if not a list
        return answer_str
    except Exception as e:
        logger.error(f"Error parsing answer: {e}")
        return str(answer_str)

def get_quality_rating(match_rate):
    """Get quality rating based on match rate (0-1)"""
    if match_rate >= 0.90:
        return "Excellent"
    elif match_rate >= 0.70:
        return "Good"
    elif match_rate >= 0.50:
        return "Fair"
    else:
        return "Poor"

def get_confidence_level(match_rate):
    """Get confidence level based on match rate (0-1)"""
    if match_rate >= 0.75:
        return "High"
    elif match_rate >= 0.50:
        return "Medium"
    else:
        return "Low"

def load_dataset():
    """Load and preprocess the Q&A dataset from CSV"""
    try:
        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'Dataset_Python_Question_Answer.csv'
        )
        if os.path.exists(dataset_path):
            df = pd.read_csv(dataset_path)
            
            # Parse answers if they're in list format
            df['Answer_Parsed'] = df['Answer'].apply(parse_answer_list)
            
            logger.info(f"✅ Dataset loaded: {len(df)} Q&A pairs")
            return df
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
    return None

def find_correct_answer(question, dataset):
    """Find the correct answer from dataset for a given question"""
    if dataset is None or dataset.empty:
        return "No matching answer found in dataset"
    
    try:
        # Normalize question
        q_clean = question.strip().lower()
        # Remove question mark for matching
        q_clean_no_qmark = q_clean.rstrip('?').strip()
        
        # Remove punctuation and extra whitespace for better matching
        import re
        q_clean_no_punct = re.sub(r'[^\w\s]', ' ', q_clean_no_qmark)
        q_clean_no_punct = ' '.join(q_clean_no_punct.split())
        
        # Strategy 1: Try exact substring match (bidirectional, more lenient)
        for idx, row in dataset.iterrows():
            dataset_q = str(row['Question']).strip().lower().rstrip('?').strip()
            dataset_q_no_punct = re.sub(r'[^\w\s]', ' ', dataset_q)
            dataset_q_no_punct = ' '.join(dataset_q_no_punct.split())
            
            # Check exact match or substring match
            if (q_clean_no_punct == dataset_q_no_punct or 
                q_clean_no_qmark in dataset_q or 
                dataset_q in q_clean_no_qmark):
                if 'Answer_Parsed' in row.index:
                    return str(row['Answer_Parsed'])
                else:
                    return parse_answer_list(row['Answer'])
        
        # Strategy 2: Find similar question using SequenceMatcher (lowered threshold to 60%)
        best_match = None
        best_ratio = 0
        for idx, row in dataset.iterrows():
            dataset_q = str(row['Question']).strip().lower().rstrip('?').strip()
            dataset_q_no_punct = re.sub(r'[^\w\s]', ' ', dataset_q)
            dataset_q_no_punct = ' '.join(dataset_q_no_punct.split())
            
            ratio = SequenceMatcher(None, q_clean_no_punct, dataset_q_no_punct).ratio()
            if ratio > best_ratio and ratio > 0.60:  # Lowered from 0.70 to 0.60
                best_ratio = ratio
                if 'Answer_Parsed' in row.index:
                    best_match = str(row['Answer_Parsed'])
                else:
                    best_match = parse_answer_list(row['Answer'])
        
        if best_match:
            logger.info(f"Found answer with {best_ratio:.1%} similarity")
            return best_match
        
        # Strategy 3: Find by first few key words (reduced to first 2 words)
        q_words = q_clean_no_qmark.split()[:2]  # First 2 words (was 3)
        if len(q_words) > 0:
            for idx, row in dataset.iterrows():
                dataset_q = str(row['Question']).strip().lower()
                if all(word in dataset_q for word in q_words):
                    if 'Answer_Parsed' in row.index:
                        ans = str(row['Answer_Parsed'])
                    else:
                        ans = parse_answer_list(row['Answer'])
                    logger.info(f"Found answer using keyword matching (first {len(q_words)} words)")
                    return ans
        
        logger.warning(f"No matching answer found for question: {question[:50]}")
        return "No matching answer found in dataset"
    except Exception as e:
        logger.error(f"Error finding answer: {e}")
        return f"Error: {str(e)}"

def find_best_matching_answer(user_answer, question, dataset):
    """Find the best matching answer from dataset based on user answer or question similarity"""
    if dataset is None or dataset.empty:
        return {"answer": "No matching answer found in dataset", "question": "N/A", "similarity": 0}

    try:
        import re

        # Normalize user answer
        ans_clean = str(user_answer).strip().lower()
        ans_clean_no_punct = re.sub(r'[^\w\s]', ' ', ans_clean)
        ans_clean_no_punct = ' '.join(ans_clean_no_punct.split())

        # Try question matching first when a parsed question is available
        if question and question.lower() != 'question not extracted from image':
            ques_clean = str(question).strip().lower()
            ques_clean_no_punct = re.sub(r'[^\w\s]', ' ', ques_clean)
            ques_clean_no_punct = ' '.join(ques_clean_no_punct.split())

            best_ques_match = None
            best_ques_ratio = 0
            best_ques_answer = None
            for idx, row in dataset.iterrows():
                dataset_ques = str(row['Question']).strip().lower()
                dataset_ques_no_punct = re.sub(r'[^\w\s]', ' ', dataset_ques)
                dataset_ques_no_punct = ' '.join(dataset_ques_no_punct.split())

                ques_ratio = SequenceMatcher(None, ques_clean_no_punct, dataset_ques_no_punct).ratio()
                if ques_ratio > best_ques_ratio:
                    best_ques_ratio = ques_ratio
                    best_ques_match = str(row['Question'])
                    best_ques_answer = str(row['Answer_Parsed'])
            if best_ques_ratio > 0.40:
                logger.info(f"Found answer by question matching with {best_ques_ratio:.1%} similarity")
                return {
                    "answer": best_ques_answer,
                    "question": best_ques_match,
                    "similarity": best_ques_ratio * 0.9
                }

        # Strategy 1: Try exact answer match / substring match
        best_match = None
        best_ratio = 0
        best_question = ""
        for idx, row in dataset.iterrows():
            dataset_ans = str(row['Answer_Parsed']).strip().lower()
            dataset_ans_no_punct = re.sub(r'[^\w\s]', ' ', dataset_ans)
            dataset_ans_no_punct = ' '.join(dataset_ans_no_punct.split())

            if (ans_clean_no_punct == dataset_ans_no_punct or
                ans_clean_no_punct in dataset_ans or
                dataset_ans in ans_clean_no_punct):
                return {
                    "answer": str(row['Answer_Parsed']),
                    "question": str(row['Question']),
                    "similarity": 1.0
                }

            ratio = SequenceMatcher(None, ans_clean_no_punct, dataset_ans_no_punct).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = str(row['Answer_Parsed'])
                best_question = str(row['Question'])

        if best_match and best_ratio > 0.40:
            logger.info(f"Found answer with {best_ratio:.1%} similarity")
            return {
                "answer": best_match,
                "question": best_question,
                "similarity": best_ratio
            }
        if best_match and best_ratio > 0:
            logger.warning(f"Low similarity match ({best_ratio:.1%}) - returning best available")
            return {
                "answer": best_match,
                "question": best_question,
                "similarity": best_ratio
            }

        # Strategy 2: Find by first few answer keywords
        ans_words = ans_clean_no_punct.split()[:3]
        if ans_words:
            for idx, row in dataset.iterrows():
                dataset_ans = str(row['Answer_Parsed']).strip().lower()
                if all(word in dataset_ans for word in ans_words):
                    logger.info(f"Found answer using answer keyword matching (first {len(ans_words)} words)")
                    return {
                        "answer": str(row['Answer_Parsed']),
                        "question": str(row['Question']),
                        "similarity": 0.50
                    }

        logger.warning(f"No matching answer found for user answer: {user_answer[:50]} or question: {(question or '')[:50]}")
        return {"answer": "No matching answer found in dataset", "question": "N/A", "similarity": 0}
    except Exception as e:
        logger.error(f"Error finding best matching answer: {e}")
        return {"answer": f"Error: {str(e)}", "question": "N/A", "similarity": 0}

# Header
st.markdown("""
<div style="text-align: center; padding: 2rem;">
    <h1>📚 Automated Answer Grading System</h1>
    <p style="font-size: 1.2rem; color: #7f8c8d;">
        Upload answer images, extract text via OCR, and get instant grading with detailed analytics
    </p>
</div>
""", unsafe_allow_html=True)

# Load dataset
dataset = load_dataset()

# Sidebar configuration
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    score_threshold = st.slider(
        "Correct Answer Threshold",
        0.0, 10.0, 5.0, 0.5,
        help="Scores above this threshold are marked as correct"
    )
    
    show_advanced = st.checkbox("Show Advanced Options", False)
    
    st.markdown("---")
    st.markdown("### 📖 Instructions")
    st.markdown("""
    1. **Upload Images**: Select one or more images containing questions and answers
    2. **Process**: Click the 'Grade Answers' button to start processing
    3. **View Results**: See individual scores and overall performance metrics
    4. **Analyze**: Check the detailed charts and statistics
    5. **Export**: Download the results as a CSV file
    """)
    
    st.markdown("---")
    st.markdown("""
    <div class="info-box">
    <strong>💡 Tip:</strong> For best results, ensure answer images are clear with good contrast 
    between text and background.
    </div>
    """, unsafe_allow_html=True)

# Check if modules are available
if not modules_available:
    st.markdown("""
    <div class="error-box">
    <strong>⚠️ Warning:</strong> Required modules not found. Please ensure all dependencies are installed.
    Run: <code>pip install -r requirements.txt</code>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 📤 Upload Answer Images")
    st.markdown("""
    Select images containing student answer sheets. The system will:
    - Extract text using OCR (EasyOCR)
    - Parse question and answer
    - Score using AI model
    """)

with col2:
    st.markdown("### 📊 Processing Information")
    st.markdown("""
    - **Input**: Image files (PNG, JPG, JPEG, BMP)
    - **OCR Engine**: EasyOCR
    - **Scoring Model**: Siamese LSTM
    - **Output**: Grades + Analytics
    """)

st.markdown("---")

# File uploader
uploaded_files = st.file_uploader(
    "Select images to grade",
    type=["png", "jpg", "jpeg", "bmp"],
    accept_multiple_files=True,
    help="Upload one or more answer sheet images"
)

if uploaded_files:
    st.markdown(f"### ✓ {len(uploaded_files)} image(s) selected")
    
    # Create tabs for file preview and processing
    tab1, tab2 = st.tabs(["👁️ Preview", "📊 Grade & Results"])
    
    with tab1:
        st.markdown("#### Image Preview")
        cols = st.columns(3)
        for idx, file in enumerate(uploaded_files):
            with cols[idx % 3]:
                image = Image.open(file)
                st.image(image, caption=file.name, use_column_width=True)
    
    with tab2:
        st.markdown("#### Upload Images & Grade Them")
        
        col1, col2 = st.columns(2)
        with col1:
            process_button = st.button(
                "🚀 Grade Answers NOW",
                key="process_btn",
                use_container_width=True,
                type="primary"
            )
        with col2:
            clear_button = st.button(
                "🗑️ Clear All",
                key="clear_btn",
                use_container_width=True
            )
        
        if clear_button:
            st.session_state.clear()
            st.rerun()
        
        if process_button:
            with st.spinner("🔄 Processing images... This may take a moment"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                all_scores = []
                all_results = []
                y_true, y_pred = [], []
                processed_count = 0
                
                for idx, uploaded_file in enumerate(uploaded_files):
                    try:
                        status_text.text(f"Processing: {uploaded_file.name} ({idx+1}/{len(uploaded_files)})")
                        progress_bar.progress((idx + 1) / len(uploaded_files))
                        
                        # Save temp file
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                            tmp.write(uploaded_file.getbuffer())
                            tmp_path = tmp.name
                        
                        # Extract text from image
                        text_list = extract_text_from_image(tmp_path)
                        
                        if not text_list:
                            st.warning(f"⚠️ No text detected in {uploaded_file.name}")
                            os.unlink(tmp_path)
                            continue
                        
                        # Join extracted text
                        raw_text = " ".join(str(item) for item in text_list)
                        
                        # Extract question and answer pair from OCR output
                        extracted = extract_question_answer_pair(raw_text)
                        if extracted['is_valid'] and extracted['answer']:
                            question = extracted['question']
                            user_answer = clean_ocr_text(extracted['answer'])
                        else:
                            question = None
                            user_answer = clean_ocr_text(raw_text)
                        if question and question.lower() == 'question not extracted from image':
                            question = None
                        if not user_answer:
                            user_answer = raw_text
                        
                        # Find best matching answer from dataset using parsed QA
                        best_match = find_best_matching_answer(user_answer, question, dataset)
                        correct_answer = best_match['answer']
                        question = best_match['question'] if best_match['question'] else 'Question not extracted from image'
                        match_similarity = best_match['similarity']
                        
                        # If similarity is very high (>0.95), give perfect score immediately
                        if match_similarity > 0.95:
                            similarity_score = 10.0
                            is_correct = True
                            quality = "Excellent"
                            confidence = "High"
                            matched_keywords = set()
                            keyword_match_rate = 1.0
                            grading_method = "PERFECT_MATCH"
                            logger.info(f"Perfect match detected ({match_similarity:.1%}) - Score: 10.0/10")
                        else:
                            # Warn if low similarity
                            if match_similarity < 0.4:
                                st.warning(f"⚠️ Low similarity match ({match_similarity:.1%}) for {uploaded_file.name} - results may be inaccurate")
                            
                            # SCORE USING HYBRID APPROACH (Gemini + Keyword Matching)
                            try:
                                # Try Gemini first, fallback to keyword matching
                                import os
                                api_key = os.getenv('GOOGLE_API_KEY')
                                
                                grading_result = hybrid_grade_answer(
                                    user_answer, 
                                    correct_answer, 
                                    question,
                                    api_key=api_key,
                                    use_gemini=True,
                                    use_keywords=True
                                )
                                
                                similarity_score = grading_result['final_score']
                                is_correct = grading_result['is_correct']
                                quality = get_quality_rating(grading_result['final_score_100'] / 100)
                                confidence = get_confidence_level(grading_result['final_score_100'] / 100)
                                matched_keywords = set(grading_result.get('key_points_covered', []))
                                keyword_match_rate = grading_result['final_score_100'] / 100
                                grading_method = grading_result['method'].upper()
                                
                                logger.info(f"Grading method: {grading_method} | Score: {similarity_score:.1f}/10")
                                    
                            except Exception as e:
                                logger.error(f"Error in hybrid grading: {e}")
                                similarity_score = 0
                                is_correct = False
                                quality = "Error"
                                confidence = "Low"
                                matched_keywords = set()
                                keyword_match_rate = 0
                                grading_method = "ERROR"
                        
                        all_scores.append(similarity_score)
                        
                        # Classify as 1 (correct) or 0 (incorrect)
                        predicted_label = 1 if is_correct else 0
                        y_true.append(1)  # Ground truth
                        y_pred.append(predicted_label)
                        
                        # Store result with correct answer
                        result = {
                            "File": uploaded_file.name,
                            "Question": question,
                            "User Answer": user_answer,
                            "Model Answer": str(correct_answer),
                            "Correct Answer": str(correct_answer),
                            "Score": round(similarity_score, 2),
                            "Quality": quality,
                            "Confidence": confidence,
                            "Status": "✓ CORRECT" if is_correct else "✗ INCORRECT",
                            "Matched Keywords": ", ".join(sorted(matched_keywords)) if matched_keywords else "None",
                            "Keyword Match %": f"{keyword_match_rate*100:.1f}%",
                            "Grading Method": grading_method
                        }
                        all_results.append(result)
                        processed_count += 1
                        
                        os.unlink(tmp_path)
                        
                    except Exception as e:
                        st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")
                        continue
                
                status_text.text(f"✓ Completed! Processed {processed_count}/{len(uploaded_files)} images")
                progress_bar.progress(1.0)
                
                if processed_count > 0:
                    # ==================== DISPLAY RESULTS IMMEDIATELY ====================
                    st.success(f"✅ Processing Complete! {processed_count}/{len(uploaded_files)} images processed successfully.")
                    
                    # ==================== KEYWORD-BASED SUMMARY ====================
                    st.markdown("---")
                    st.markdown("## 📊 KEYWORD-BASED GRADING SUMMARY")
                    
                    # Calculate summary statistics from keyword matching
                    correct_count = sum(1 for result in all_results if result['Status'] == "✓ CORRECT")
                    incorrect_count = sum(1 for result in all_results if result['Status'] == "✗ INCORRECT")
                    avg_score = sum(result['Score'] for result in all_results) / len(all_results) if all_results else 0
                    avg_match_rate = sum(float(result['Keyword Match %'].rstrip('%')) for result in all_results) / len(all_results) / 100 if all_results else 0
                    
                    # Display key metrics prominently
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric(
                            "✓ Correct Answers",
                            f"{correct_count}/{len(all_results)}",
                            f"{correct_count/len(all_results)*100:.0f}%"
                        )
                    
                    with col2:
                        st.metric(
                            "✗ Incorrect Answers",
                            f"{incorrect_count}/{len(all_results)}",
                            f"{incorrect_count/len(all_results)*100:.0f}%"
                        )
                    
                    with col3:
                        st.metric(
                            "📊 Avg Score",
                            f"{avg_score:.2f}/10",
                            f"({avg_score*10:.0f}%)"
                        )
                    
                    with col4:
                        st.metric(
                            "🔑 Avg Keyword Match",
                            f"{avg_match_rate:.1%}",
                            f"({avg_match_rate*100:.0f}%)"
                        )
                    
                    st.markdown("---")
                    
                    # ==================== ACCURACY GRAPHS ====================
                    st.markdown("## 📈 ACCURACY GRAPHS")
                    
                    try:
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            try:
                                # Pie chart - Answer Distribution
                                fig_pie = go.Figure(data=[go.Pie(
                                    labels=['✓ Correct', '✗ Incorrect'],
                                    values=[correct_count, incorrect_count],
                                    marker=dict(colors=['#27ae60', '#e74c3c']),
                                    textinfo="label+percent+value"
                                )])
                                fig_pie.update_layout(
                                    title="Answer Distribution (Correct vs Incorrect)",
                                    height=400,
                                    font=dict(size=12)
                                )
                                st.plotly_chart(fig_pie, use_container_width=True, key="pie_chart_metrics")
                            except Exception as e:
                                st.error(f"Error generating pie chart: {e}")
                                logger.error(f"Pie chart error: {e}")
                        
                        with col2:
                            try:
                                # Bar chart - Score Distribution
                                if all_scores:
                                    fig_bar = go.Figure(data=[go.Bar(
                                        x=list(range(1, len(all_scores)+1)),
                                        y=all_scores,
                                        text=[f'{v:.1f}' for v in all_scores],
                                        textposition='outside',
                                        marker=dict(color=all_scores, colorscale='Viridis', showscale=True),
                                        name='Score'
                                    )])
                                    fig_bar.update_layout(
                                        title="Individual Answer Scores (0-10)",
                                        height=400,
                                        xaxis_title="Answer #",
                                        yaxis_title="Score",
                                        yaxis=dict(range=[0, 10.5]),
                                        showlegend=False
                                    )
                                    st.plotly_chart(fig_bar, use_container_width=True, key="bar_chart_metrics")
                            except Exception as e:
                                st.error(f"Error generating bar chart: {e}")
                                logger.error(f"Bar chart error: {e}")
                    except Exception as e:
                        st.error(f"Error in graph generation section: {e}")
                        logger.error(f"Graph section error: {e}")
                    
                    # Score histogram
                    st.markdown("#### 📈 Score Distribution Histogram")
                    try:
                        if all_scores:
                            fig_hist = px.histogram(
                                x=all_scores,
                                nbins=15,
                                labels={'x': 'Score (0-10)', 'y': 'Frequency'},
                                title="Score Distribution Across All Answers",
                                color_discrete_sequence=['#3498db']
                            )
                            fig_hist.add_vline(
                                x=5.0,
                                line_dash="dash",
                                line_color="red",
                                annotation_text="Correct Threshold: 5.0",
                                annotation_position="top right"
                            )
                            fig_hist.update_layout(height=400, showlegend=False)
                            st.plotly_chart(fig_hist, use_container_width=True)
                    except Exception as e:
                        st.warning(f"Could not generate histogram: {e}")
                        logger.error(f"Histogram error: {e}")
                    
                    st.markdown("---")
                    
                    # ==================== DETAILED Q&A RESULTS ====================
                    st.markdown("## 📋 DETAILED RESULTS - STUDENT vs CORRECT ANSWERS")
                    
                    for idx, result in enumerate(all_results):
                        with st.container():
                            # Color based on correctness
                            status_color = "🟢" if result['Status'] == "✓ CORRECT" else "🔴"
                            
                            with st.expander(
                                f"{status_color} Q{idx+1}: {result['Question'][:70]}... | Score: {result['Score']}/10 | {result['Status']}",
                                expanded=(idx == 0)
                            ):
                                # Two column layout
                                col1, col2 = st.columns([1, 1])
                                
                                with col1:
                                    st.markdown("### 📝 **QUESTION**")
                                    st.write(result['Question'])
                                    
                                    st.markdown("### 👤 **STUDENT'S ANSWER**")
                                    st.warning(result['User Answer'])
                                    
                                with col2:
                                    st.markdown("### ✅ **CORRECT ANSWER (from Dataset)**")
                                    st.success(result['Correct Answer'])
                                
                                # Grading analysis display
                                st.markdown("---")
                                st.markdown("### 📊 **GRADING ANALYSIS**")
                                
                                # Match percentage display
                                match_pct = result.get("Keyword Match %", "0%")
                                match_value = float(match_pct.rstrip('%')) / 100
                                
                                # Color-coded progress bar based on match percentage
                                if match_value >= 0.75:
                                    color = "🟢"  # Green - Good
                                elif match_value >= 0.50:
                                    color = "🟡"  # Yellow - Fair
                                else:
                                    color = "🔴"  # Red - Poor
                                
                                st.progress(match_value, text=f"{color} Keyword Match: {match_pct}")
                                
                                # Metrics row
                                st.markdown("")
                                metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
                                
                                with metric_col1:
                                    st.metric("📊 Score", f"{result['Score']}/10")
                                
                                with metric_col2:
                                    st.metric("Quality", result.get('Quality', 'N/A'))
                                
                                with metric_col3:
                                    st.metric("Confidence", result.get('Confidence', 'N/A'))
                                
                                with metric_col4:
                                    status_emoji = "✓" if result['Status'] == "✓ CORRECT" else "✗"
                                    st.metric("Status", result['Status'])
                                
                                with metric_col5:
                                    method = result.get('Grading Method', 'KEYWORD')
                                    method_emoji = "🤖" if method == "GEMINI" else "🔑"
                                    st.metric("Method", f"{method_emoji} {method}")
                    
                    st.markdown("---")
                    
                    # ==================== RESULTS TABLE ====================
                    st.markdown("## 📊 COMPLETE RESULTS TABLE")
                    results_df = pd.DataFrame(all_results)
                    st.dataframe(results_df, use_container_width=True, hide_index=True)
                    
                    # Download option
                    st.markdown("### 💾 Export Results")
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="grading_results.csv",
                        mime="text/csv",
                        help="Download all results in CSV format"
                    )
                else:
                    st.error("❌ No images were successfully processed. Please check your images and try again.")

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #7f8c8d; padding: 2rem;">
    <p>Made with ❤️ for Automated Answer Grading | Powered by EasyOCR + Siamese LSTM</p>
</div>
""", unsafe_allow_html=True)
