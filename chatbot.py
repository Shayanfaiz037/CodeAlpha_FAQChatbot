
import json
import re
import tkinter as tk
from tkinter import scrolledtext

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Load FAQ data
with open("faq_data.json", "r", encoding="utf-8") as file:
    faqs = json.load(file)

# Step 2: Initialize NLP stemmer
stemmer = PorterStemmer()

# Step 3: Preprocess text
def preprocess(text):

    # Convert text into lowercase
    text = text.lower()

    # Tokenization
    words = re.findall(r"[a-zA-Z]+", text)

    # Remove common words
    stop_words = {
        "the", "is", "are", "a", "an", "to",
        "how", "what", "where", "can", "do",
        "i", "my", "and", "in", "for"
    }

    # Stemming and cleaning
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return words

# Step 4: Prepare FAQ questions
faq_questions = [
    faq["question"] + " " + " ".join(faq["keywords"])
    for faq in faqs
]

# Step 5: Convert FAQs into numerical vectors
vectorizer = TfidfVectorizer(
    tokenizer=preprocess,
    token_pattern=None,
    lowercase=False
)

faq_vectors = vectorizer.fit_transform(faq_questions)

# Step 6: Find the best matching answer
def get_answer(user_question):

    if not user_question.strip():
        return "Please enter a question."

    if user_question.lower().strip() in [
        "hi", "hello", "hey"
    ]:
        return "Hello! Welcome to the FAQ Chatbot. How can I help you?"

    # Convert user question into vector
    user_vector = vectorizer.transform([user_question])

    # Calculate cosine similarity
    similarity = cosine_similarity(
        user_vector,
        faq_vectors
    )

    # Find highest similarity score
    best_match = similarity.argmax()

    best_score = similarity[0][best_match]

    # Similarity threshold
    if best_score < 0.18:
        return "Sorry, I couldn't understand your question. Please try again."

    return faqs[best_match]["answer"]

# Step 7: Create chatbot GUI
def send_message():

    user_question = entry.get().strip()

    if not user_question:
        return

    chat_area.config(state=tk.NORMAL)

    chat_area.insert(
        tk.END,
        "You: " + user_question + "\n"
    )

    answer = get_answer(user_question)

    chat_area.insert(
        tk.END,
        "Bot: " + answer + "\n\n"
    )

    chat_area.config(state=tk.DISABLED)

    chat_area.see(tk.END)

    entry.delete(0, tk.END)

# Step 8: Main window
root = tk.Tk()

root.title("FAQ Chatbot")

root.geometry("600x500")

root.configure(bg="#f0f0f0")

# Heading
heading = tk.Label(
    root,
    text="FAQ Chatbot",
    font=("Arial", 20, "bold"),
    bg="#f0f0f0"
)

heading.pack(pady=15)

# Chat area
chat_area = scrolledtext.ScrolledText(
    root,
    width=65,
    height=20,
    font=("Arial", 11),
    state=tk.DISABLED
)

chat_area.pack(padx=15, pady=10)

# Input field
entry = tk.Entry(
    root,
    width=45,
    font=("Arial", 12)
)

entry.pack(side=tk.LEFT, padx=(20, 5), pady=10)

# Send button
send_button = tk.Button(
    root,
    text="Send",
    command=send_message,
    bg="blue",
    fg="white",
    font=("Arial", 11, "bold")
)

send_button.pack(side=tk.LEFT, padx=5)

# Enter key support
entry.bind("<Return>", lambda event: send_message())

# Welcome message
chat_area.config(state=tk.NORMAL)

chat_area.insert(
    tk.END,
    "Bot: Hello! Welcome to FAQ Chatbot.\n"
    "Ask me anything about college services.\n\n"
)

chat_area.config(state=tk.DISABLED)

# Run application
root.mainloop()