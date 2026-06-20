import json
import os
import ssl
import string
import streamlit as st
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- page configuration ---
st.set_page_config(
    page_title="E-Commerce Help Center FAQ Bot",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- download nltk resources ---
# We cache this resource so it only runs once per session start
@st.cache_resource
def download_nltk_resources():
    # Bypass SSL verification issues for downloading NLTK resources
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context

    try:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        nltk.download('stopwords', quiet=True)
    except Exception as e:
        st.error(f"Error downloading NLTK packages: {e}")

download_nltk_resources()

# --- load faq dataset ---
@st.cache_data
def load_faqs():
    # If the JSON file doesn't exist, we fall back to a hardcoded dictionary structure
    json_path = os.path.join(os.path.dirname(__file__), "faq_data.json")
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        # Fallback dataset if file is not found
        return [
            {
                "id": 1,
                "question": "How long does shipping take and how can I track my order?",
                "answer": "Standard shipping takes 3-5 business days. Once your order has shipped, you will receive an email containing a tracking link to monitor your package in real-time."
            },
            {
                "id": 2,
                "question": "What is your return policy?",
                "answer": "We offer a 30-day return policy on all unused items in their original packaging. Return shipping is free, and you can print a prepaid return label from our Returns Center."
            },
            {
                "id": 3,
                "question": "What payment methods do you accept?",
                "answer": "We accept all major credit and debit cards (Visa, MasterCard, American Express, Discover), as well as PayPal, Apple Pay, and Google Pay."
            },
            {
                "id": 4,
                "question": "Can I cancel or change my order after placing it?",
                "answer": "You can cancel or modify your order within 30 minutes of placing it. After that window, the order is sent to our warehouse for packing and shipping, and cannot be changed."
            },
            {
                "id": 5,
                "question": "How long does it take to get a refund?",
                "answer": "Once we receive and inspect your return, refunds are processed within 5-7 business days. The refund will be credited back to your original payment method."
            },
            {
                "id": 6,
                "question": "How do I reset my account password?",
                "answer": "To reset your password, click the 'Forgot Password' link on the login page. Enter your email address, and we will send you a secure link to create a new password."
            }
        ]

# --- text preprocessing ---
def preprocess_text(text):
    """
    Cleans text by converting to lowercase, tokenizing,
    and removing standard English stop words and punctuation.
    """
    if not text:
        return ""
    
    # 1. Convert to lowercase
    text = text.lower()
    
    # 2. Tokenize text
    tokens = nltk.word_tokenize(text)
    
    # 3. Filter out stopwords and punctuation
    stop_words = set(stopwords.words('english'))
    punctuation_set = set(string.punctuation)
    
    cleaned_tokens = [
        token for token in tokens
        if token not in stop_words and token not in punctuation_set
    ]
    
    # 4. Join tokens back into a single string for Vectorizer
    return " ".join(cleaned_tokens)

# --- similarity matching engine ---
def find_best_faq_match(user_query, faq_data, threshold=0.3):
    """
    Matches the user query against FAQ questions (and their alternates)
    using TF-IDF and Cosine Similarity.
    Returns the best matching FAQ item and the similarity score.
    """
    # Preprocess user query
    user_cleaned = preprocess_text(user_query)
    
    # If the user query becomes empty after removing stopwords/punctuation (e.g., "what is this?"),
    # we return a similarity of 0 to trigger the fallback response.
    if not user_cleaned.strip():
        return None, 0.0
    
    # Build a map of preprocessed questions to their corresponding FAQ items
    faq_map = []  # List of tuples: (cleaned_text, faq_item)
    for faq in faq_data:
        # Include main question
        faq_map.append((preprocess_text(faq['question']), faq))
        # Include alternate questions
        for alt in faq.get('alternates', []):
            faq_map.append((preprocess_text(alt), faq))
            
    # Extract all preprocessed texts
    corpus = [item[0] for item in faq_map if item[0]]
    
    if not corpus:
        return None, 0.0
        
    # Initialize TF-IDF Vectorizer and fit on all questions
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    # Transform the user query
    user_vector = vectorizer.transform([user_cleaned])
    
    # Compute Cosine Similarity between user query and all entries in the corpus
    similarities = cosine_similarity(user_vector, tfidf_matrix).flatten()
    
    # Find the index of the highest similarity score
    best_idx = similarities.argmax()
    best_score = similarities[best_idx]
    
    # Check if similarity meets the threshold
    if best_score >= threshold:
        matched_faq = faq_map[best_idx][1]
        return matched_faq, best_score
    else:
        return None, best_score


# --- main application ---
def main():
    # Load FAQ data
    faq_data = load_faqs()

    # --- UI Layout: Custom CSS styling ---
    st.markdown("""
        <style>
        .main {
            background-color: #0e1117;
            color: #ffffff;
        }
        .stButton>button {
            border-radius: 20px;
            border: 1px solid #ff4b4b;
            color: #ff4b4b;
            background-color: transparent;
        }
        .stButton>button:hover {
            background-color: #ff4b4b;
            color: white;
        }
        .sidebar-header {
            font-size: 20px;
            font-weight: bold;
            color: #ff4b4b;
            margin-bottom: 15px;
        }
        .faq-card {
            background-color: #1e293b;
            padding: 12px;
            border-radius: 8px;
            margin-bottom: 10px;
            border-left: 4px solid #ff4b4b;
        }
        .faq-q {
            font-weight: bold;
            font-size: 14px;
            color: #e2e8f0;
        }
        .confidence-badge {
            font-size: 11px;
            color: #888888;
            margin-top: -8px;
            display: block;
        }
        </style>
    """, unsafe_allow_html=True)

    # --- Sidebar Configuration ---
    st.sidebar.markdown("<div class='sidebar-header'>🔧 Control Panel</div>", unsafe_allow_html=True)
    
    # Threshold slider
    similarity_threshold = st.sidebar.slider(
        "Similarity Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
        help="Higher values require closer question matching to return an answer. If matching confidence falls below this threshold, the fallback response is displayed."
    )
    
    # Clear Chat Button
    if st.sidebar.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
        
    st.sidebar.markdown("---")
    st.sidebar.markdown("<div class='sidebar-header'>💡 Sample FAQ Questions</div>", unsafe_allow_html=True)
    st.sidebar.caption("Try asking variations of these questions to test matching capabilities:")
    
    for faq in faq_data:
        st.sidebar.markdown(
            f"<div class='faq-card'><div class='faq-q'>❓ {faq['question']}</div></div>", 
            unsafe_allow_html=True
        )

    # --- Chatbot Area ---
    st.title("🛒 E-Commerce Support Chatbot")
    st.markdown(
        "Welcome! I am your AI-powered assistant. Ask me questions about our **shipping, returns, payment methods, order modifications, refunds, or password recovery**."
    )
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! How can I help you today with your order or account?", "score": None}
        ]

    # Display chat messages from history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("score") is not None:
                st.markdown(f"<span class='confidence-badge'>Confidence Score: {message['score']:.2f}</span>", unsafe_allow_html=True)

    # User Input
    if user_query := st.chat_input("Ask a question (e.g., How do I reset my password? or Tell me about refunds)"):
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(user_query)
        
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": user_query, "score": None})
        
        # Get chatbot response
        best_match, score = find_best_faq_match(user_query, faq_data, threshold=similarity_threshold)
        
        if best_match:
            response = best_match["answer"]
            display_score = score
        else:
            response = "I'm sorry, I didn't quite catch that. Could you please rephrase your question?"
            display_score = score

        # Display assistant response in chat message container
        with st.chat_message("assistant"):
            st.markdown(response)
            st.markdown(f"<span class='confidence-badge'>Confidence Score: {display_score:.2f}</span>", unsafe_allow_html=True)
            
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response, "score": display_score})

if __name__ == "__main__":
    main()
