import csv
import os
import random
import time
import re
from difflib import SequenceMatcher
import numpy as np
from dotenv import load_dotenv
import groq  # Groq API client

# ==========================
# 1. Setup Groq API Key
# ==========================
load_dotenv()
GROQ_API_KEY = os.getenv("HF_API_TOKEN")
client = groq.Client(api_key=GROQ_API_KEY)

# ==========================
# 2. Load and Preprocess Dataset
# ==========================
from paths import MATH_DATASET_CSV

DATASET_PATH = MATH_DATASET_CSV

def load_dataset(path=DATASET_PATH):
    dataset = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dataset.append({
                "id": row["question_id"],
                "type": row["type"],
                "problem": row["problem"],
                "difficulty": row["difficulty_label"],
                "answer": row["answer"],
                "hint": row["hint"],
            })
    return dataset

dataset = load_dataset()
print(f"📚 Loaded {len(dataset)} math problems.")

# ==========================
# 3. Utility Functions
# ==========================
def similar(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

def find_closest_problem(user_input):
    best_match = None
    best_score = 0
    for row in dataset:
        score = similar(user_input, row["problem"])
        if score > best_score:
            best_score = score
            best_match = row
    return best_match, best_score
def ask_llm(prompt):
    """
    Query the Groq LLM model.
    """
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",  # or another available Groq model
            messages=[
                {"role": "system", "content": "You are a helpful math tutor. Provide clear, encouraging guidance to students."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=200,
            temperature=0.4
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"(⚠️ Groq API Error: {e})"
    
def is_answer(user_input):
    if any(c.isdigit() for c in user_input) or "=" in user_input:
        return True
    return False

def clean_text(text):
    text = re.sub(r"\\\[|\\\]|\\\(|\\\)", "", text)  # remove LaTeX brackets
    text = re.sub(r"[^\x00-\x7F]+", "", text)        # remove non-ASCII
    text = re.sub(r"\s+", " ", text).strip()         # normalize spaces
    return text

# ==========================
# 4. Logging Student Attempts
# ==========================
def log_attempt(student_id, problem, student_answer, correct_answer, result, duration):
    file_exists = os.path.exists("student_chat_log.csv")
    with open("student_chat_log.csv", "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["student_id", "problem", "student_answer", "correct_answer", "result", "duration_seconds"])
        writer.writerow([student_id, problem, student_answer, correct_answer, result, round(duration, 2)])

# ==========================
# 5. Generate Random Problems
# ==========================
def generate_problem(level="Easy"):
    row = random.choice([row for row in dataset if row["difficulty"] == level])
    return row["problem"], row["answer"]

# ==========================
# 6. Chatbot Logic
# ==========================
def chatbot(student_id="student1"):
    print("\n🤖 Math Tutor is ready! Type 'quit' anytime to exit.\n")
    
    current_problem, correct_answer = generate_problem()
    print(f"Exercise: {current_problem}")

    attempt_count = 0

    while True:
        start_time = time.time()
        user_input = input("You: ").strip()
        end_time = time.time()
        duration = end_time - start_time

        if user_input.lower() in ["quit", "exit", "stop"]:
            print("👋 Goodbye! Keep practicing your math!")
            break

        if is_answer(user_input):
            attempt_count += 1
            result = "correct" if user_input.strip() == correct_answer else "wrong"
            log_attempt(student_id, current_problem, user_input, correct_answer, result, duration)

            if result == "correct":
                feedback = ask_llm(
                    f"The student answered {user_input} correctly for the problem '{current_problem}'. "
                    f"Give encouraging feedback in one line."
                )
                print(f"Chatbot: ✅ {feedback}")
                current_problem, correct_answer = generate_problem()
                print(f"\nNew Exercise: {current_problem}")
                attempt_count = 0
            else:
                if attempt_count == 1:
                    hint = ask_llm(
                        f"The student answered {user_input} for '{current_problem}', but the correct answer is {correct_answer}. "
                        "Give a hint to help them find the answer without revealing it."
                    )
                    print(f"Chatbot: ❌ {clean_text(hint)}")
                else:
                    explanation = ask_llm(
                        clean_text(f"The student answered {user_input} for '{current_problem}', but the correct answer is {correct_answer}. "
                        "Explain the correct steps clearly and kindly.")
                    )
                    print(f"Chatbot: {clean_text(explanation)}")
                    print("Let's move to a new problem!\n")
                    current_problem, correct_answer = generate_problem()
                    print(f"New Exercise: {current_problem}")
                    attempt_count = 0
        else:
            matched_row, score = find_closest_problem(user_input)
            if matched_row and score > 0.6:
                context = f"Problem: {matched_row['problem']}\nAnswer: {matched_row['answer']}\nHint: {matched_row['hint']}"
                reply = ask_llm(clean_text(f"Student asked: '{user_input}'. Use this context:\n{context}\nExplain step by step in a friendly way."))
            else:
                reply = ask_llm(f"Student said: '{user_input}'. Explain or respond as a math tutor.")
            print(f"Chatbot: {reply}\n")

# ==========================
# 7. Run the Chatbot
# ==========================
if __name__ == "__main__":
    chatbot()
