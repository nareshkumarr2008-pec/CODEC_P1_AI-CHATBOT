import string
import time
import sys

# --- 1. INITIALIZATION & IMPORTS ---
try:
    print("Initializing AI components... Please wait.")
    import nltk
    from textblob import TextBlob
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    # Required for TextBlob to process sentences
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True) 
except ImportError:
    print("Error: Missing libraries. Run: pip install scikit-learn textblob")
    sys.exit()

# --- 2. KNOWLEDGE BASE ---
faq_data = {
    "greetings": "Hello! Welcome to our support center. How can I assist you today?",
    "hours": "Our support team is available Monday through Friday, 9:00 AM to 6:00 PM EST.",
    "shipping": "Standard shipping usually takes 3-5 business days.",
    "refunds": "We offer a 30-day money-back guarantee. Would you like the return link?",
    "payment": "We accept all major credit cards, PayPal, and Apple Pay.",
    "thanks": "You're very welcome! Is there anything else?",
    "human": "I'm connecting you to a live representative now. Please wait..."
}

# --- 3. LOGIC FUNCTIONS ---
def log_conversation(user_input, bot_response):
    """Saves chat history to a text file."""
    try:
        with open("chat_logs.txt", "a", encoding="utf-8") as f:
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"[{timestamp}] User: {user_input}\n")
            f.write(f"[{timestamp}] Bot: {bot_response}\n\n")
    except Exception:
        pass # Fail silently if file writing issues occur

def preprocess(text):
    """Clean text: lowercase and remove punctuation."""
    text = text.lower()
    return "".join([char for char in text if char not in string.punctuation])

def analyze_sentiment(text):
    """Detects if user is angry using Polarity (scale -1 to 1)."""
    analysis = TextBlob(text)
    return "negative" if analysis.sentiment.polarity < -0.3 else "neutral"

def get_bot_response(user_input):
    # Check for anger first
    if analyze_sentiment(user_input) == "negative":
        return "I can see you're frustrated. I'm escalating this to a human manager right now."

    # Intent Matching using TF-IDF and Cosine Similarity
    questions = list(faq_data.keys())
    processed_questions = [preprocess(q) for q in questions]
    processed_input = preprocess(user_input)
    
    vectorizer = TfidfVectorizer()
    all_texts = processed_questions + [processed_input]
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    
    # Compare user input (last row) to FAQ intents (rest of rows)
    similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    idx = similarities.argsort()[0][-1]
    score = similarities[0][idx]
    
    if score < 0.25:
        return "I'm not quite sure. Could you rephrase that, or would you like to speak to a human?"
    
    return faq_data[questions[idx]]

# --- 4. MAIN EXECUTION ---
if __name__ == "__main__":
    print("\n" + "="*40)
    print("       AI CUSTOMER SUPPORT ACTIVE        ")
    print("      (Type 'exit' or 'quit' to stop)     ")
    print("="*40 + "\n")
    
    while True:
        try:
            user_text = input("Customer: ").strip()
            
            if not user_text:
                continue

            if user_text.lower() in ['exit', 'quit', 'bye']:
                print("Bot: Thank you for reaching out. Goodbye!")
                break
            
            # Simple typing simulation
            print("Bot is thinking...", end="\r")
            time.sleep(0.6)
            
            response = get_bot_response(user_text)
            print(f"Bot: {response}\n")
            log_conversation(user_text, response)

        except KeyboardInterrupt:
            print("\n\nBot: Session terminated. Have a nice day!")
            break