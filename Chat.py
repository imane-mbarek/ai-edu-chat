import random
import time
import csv
import openai
import os, re
import pandas as pd
from difflib import SequenceMatcher
from transformers import BertTokenizer, BertModel
import torch
from torch.nn.functional import cosine_similarity
from word2number import w2n

# ==========================
# 1. Configuration & Global Setup
# ==========================
# Set your OpenAI API key
openai.api_key = os.getenv("key_openai_gen")

# Placeholder for MathBERT model - will be loaded once
tokenizer = None
model = None

# ==========================
# 2. Utility Functions (from your original generative_ai.py)
# ==========================
def ask_llm(prompt, system_message="You are a helpful math tutor for middle school students."):
    """Query the LLM (GPT) with a prompt."""
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt},
            ],
            max_tokens=300, # Increased max_tokens for better explanations
            temperature=0.4,
        )
        return response["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"Error calling OpenAI API: {e}")
        return "I'm having trouble connecting right now. Please try again!"

def log_attempt(student_id, problem, student_answer, correct_answer, result, duration, help_requested=False):
    file_exists = os.path.exists("student_log_combined.csv")
    with open("student_log_combined.csv", "a", newline="", encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["student_id", "problem", "student_answer", "correct_answer", "result", "duration_seconds", "help_requested"])
        writer.writerow([
            student_id,
            problem,
            student_answer,
            correct_answer,
            result,
            round(duration, 2),
            help_requested
        ])

# ==========================
# 3. NLP (MathBERT) Integration
# ==========================
# This function is crucial, so we'll make sure it's robust.
# Re-implementing latex_to_text as it was in utils.py
def latex_to_text(text):
    if not isinstance(text, str):
        return str(text) # Ensure it's a string, even if it's a number

    # Basic LaTeX to text conversion (can be expanded)
    text = text.replace(r"\frac{", "(").replace("}{", "/").replace("}", ")")
    text = text.replace(r"\times", "*")
    text = text.replace(r"\\", " ")
    text = re.sub(r'\$[^\$]*\$', '', text) # Remove inline math if it's not simple
    text = re.sub(r'\\text{[^}]+}', lambda m: m.group(0)[6:-1], text) # Extract text from \text{}
    text = re.sub(r'[^\x00-\x7F]+', '', text) # Remove non-ASCII characters
    return text.strip()


def load_mathbert_model():
    global tokenizer, model
    if tokenizer is None or model is None:
        print("🔄 Loading MathBERT model (this may take a minute the first time)...")
        tokenizer = BertTokenizer.from_pretrained("tbs17/MathBERT", output_hidden_states=True)
        model = BertModel.from_pretrained("tbs17/MathBERT")
        model.eval()
        print("✅ MathBERT model loaded.")

def get_embedding(text: str) -> torch.Tensor:
    """Get CLS embedding from MathBERT for given text."""
    load_mathbert_model() # Ensure model is loaded
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        embedding = outputs.last_hidden_state[:, 0, :]
    return embedding.squeeze(0)

def eval_numeric_expression(text):
    """Evaluate numeric expressions safely."""
    text = text.replace("×", "*").replace("x", "*").replace("X", "*")
    text = text.replace("^", "**")
    # Allow only digits, basic operators, and parentheses for evaluation
    text = re.sub(r"[^\d\+\-\*\/\.\(\) ]", "", text)
    try:
        # Using a restricted scope for eval to prevent arbitrary code execution
        return str(eval(text, {"__builtins__": None}, {}))
    except:
        return None

def is_answer_correct_bert(user_input: str, correct_answer: str, threshold: float = 0.85) -> bool:
    """Compare numeric values, words, or embeddings using MathBERT."""
    user_text = latex_to_text(user_input).strip().lower()
    correct_text = latex_to_text(correct_answer).strip().lower()

    # 1. Direct numeric evaluation
    user_val = eval_numeric_expression(user_text)
    correct_val = eval_numeric_expression(correct_text)
    if user_val is not None and correct_val is not None:
        # Compare as floats for numerical accuracy
        try:
            if abs(float(user_val) - float(correct_val)) < 1e-6: # Tolerance for float comparison
                return True
        except ValueError:
            pass # Not numeric, continue to next checks

    # 2. Word to number conversion
    try:
        user_val2 = str(w2n.word_to_num(user_text.replace("-", " ")))
        correct_val2 = str(w2n.word_to_num(correct_text.replace("-", " ")))
        if user_val2 == correct_val2:
            return True
    except:
        pass

    # 3. Semantic similarity with MathBERT (if not directly numeric/w2n match)
    emb1 = get_embedding(user_text)
    emb2 = get_embedding(correct_text)
    sim = cosine_similarity(emb1.unsqueeze(0), emb2.unsqueeze(0)).item()
    # print(f"DEBUG: User: '{user_text}', Correct: '{correct_text}', Similarity: {sim}") # For debugging
    return sim >= threshold

# ==========================
# 4. Math Problem Generator (from your ml.py)
# ==========================
def generate_problem(level="easy"):
    a, b = 0, 0
    op = random.choice(["+", "-", "*"])

    if level == "easy":
        a, b = random.randint(1, 20), random.randint(1, 20)
    elif level == "medium":
        a, b = random.randint(10, 100), random.randint(10, 100)
    else: # hard
        a, b = random.randint(100, 500), random.randint(100, 500)
        # Add division for harder problems, ensure no division by zero
        if random.random() < 0.3: # 30% chance for division in hard level
            op = "/"
            b = random.randint(1, 20) # Keep divisor small for cleaner answers
            a = a * b # Ensure 'a' is a multiple of 'b' for integer division

    problem_str = f"{a} {op} {b}"
    if op == "+":
        answer = a + b
    elif op == "-":
        answer = a - b
    elif op == "*":
        answer = a * b
    else: # division
        answer = a / b

    return problem_str, str(answer) # Return answer as string for consistency


# ==========================
# 5. Intent Detection (from your ml.py, enhanced)
# ==========================
def classify_intent(user_input: str) -> str:
    text = user_input.lower().strip()
    if any(word in text for word in ["hint", "help", "clue", "stuck", "idk", "guide me"]):
        return "ask_hint"
    elif any(word in text for word in ["solution", "solve", "show me how", "what's the answer", "explain the answer"]):
        return "ask_solution"
    # Improved answer detection using MathBERT's logic
    # This might require some contextual checks later, but for now, if it's a number/expression
    if re.fullmatch(r"[-+]?\d*\.?\d+|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b(?:[-\s]*(?:hundred|thousand))*\b", text):
        return "answer_attempt"
    # Fallback for general questions
    return "ask_general_explanation"

# ==========================
# 6. Chatbot Main Loop
# ==========================
def combined_chatbot():
    print("🤖 Welcome to your AI Math Tutor! (Powered by Generative AI, ML, and MathBERT)")
    print("Type 'quit' to exit. You can also ask for 'hint' or 'solution'.\n")

    student_id = "student1" # Could be dynamically assigned
    current_problem = None
    correct_answer = None
    attempt_count = 0
    help_requested_for_problem = False

    while True:
        if current_problem is None:
            current_problem, correct_answer = generate_problem("easy") # Start with easy
            print(f"📝 New Problem: {current_problem}")
            attempt_count = 0
            help_requested_for_problem = False

        start_time = time.time()
        user_input = input("👉 You: ").strip()
        end_time = time.time()
        duration = end_time - start_time

        if user_input.lower() in ["quit", "exit", "stop"]:
            print("👋 Goodbye! Keep up the great work!")
            break

        intent = classify_intent(user_input)
        chatbot_response = ""
        current_result = "N/A" # Default for logging

        if intent == "answer_attempt":
            attempt_count += 1
            is_correct = is_answer_correct_bert(user_input, correct_answer)

            if is_correct:
                chatbot_response = ask_llm(
                    f"The student answered '{user_input}' for '{current_problem}'. The correct answer is '{correct_answer}'. "
                    "Give positive, encouraging feedback, and briefly confirm why it's correct. Then, suggest moving to the next problem.",
                    system_message="You are a highly encouraging and clear math tutor."
                )
                print(f"Chatbot: {chatbot_response}\n")
                print("🎉 Great job! Moving to a new problem...")
                current_result = "correct"
                log_attempt(student_id, current_problem, user_input, correct_answer, current_result, duration, help_requested_for_problem)
                current_problem = None # Trigger a new problem in the next loop
            else:
                current_result = "wrong"
                if attempt_count == 1:
                    chatbot_response = ask_llm(
                        f"The student answered '{user_input}' for '{current_problem}'. The correct answer is '{correct_answer}'. "
                        "The answer is incorrect. Provide a helpful hint without directly giving the solution, encouraging them to try again.",
                        system_message="You are a patient and supportive math tutor giving hints."
                    )
                    print(f"Chatbot: ❌ Not quite right. {chatbot_response}\n")
                    print("Keep trying!")
                else: # 2nd or more attempts
                    chatbot_response = ask_llm(
                        f"The student answered '{user_input}' for '{current_problem}'. The correct answer is '{correct_answer}'. "
                        "The answer is incorrect. Explain the step-by-step solution clearly, then suggest moving to a new problem.",
                        system_message="You are a clear and concise math tutor explaining solutions."
                    )
                    print(f"Chatbot: ❌ Still not quite there. {chatbot_response}\n")
                    print("Let's try a new problem!\n")
                    log_attempt(student_id, current_problem, user_input, correct_answer, current_result, duration, help_requested_for_problem)
                    current_problem = None # Trigger a new problem in the next loop
            # Log every attempt, regardless of correct/wrong
            if current_problem is not None: # Log only if problem is still active
                log_attempt(student_id, current_problem, user_input, correct_answer, current_result, duration, help_requested_for_problem)

        elif intent == "ask_hint":
            help_requested_for_problem = True
            chatbot_response = ask_llm(
                f"The student needs a hint for the problem: '{current_problem}'. The correct answer is '{correct_answer}'. "
                "Provide a brief, helpful hint that guides them towards the solution without giving it away.",
                system_message="You are a resourceful math tutor providing hints."
            )
            print(f"Chatbot: 💡 {chatbot_response}\n")
            log_attempt(student_id, current_problem, user_input, correct_answer, "hint_asked", duration, help_requested_for_problem)

        elif intent == "ask_solution":
            help_requested_for_problem = True
            chatbot_response = ask_llm(
                f"The student asked for the solution to the problem: '{current_problem}'. The correct answer is '{correct_answer}'. "
                "Provide the complete step-by-step solution clearly, then suggest moving to a new problem.",
                system_message="You are a thorough math tutor explaining solutions."
            )
            print(f"Chatbot: 📚 Here's the solution: {chatbot_response}\n")
            print("Let's try a new problem!\n")
            current_result = "solution_asked"
            log_attempt(student_id, current_problem, user_input, correct_answer, current_result, duration, help_requested_for_problem)
            current_problem = None # Trigger a new problem in the next loop

        elif intent == "ask_general_explanation":
            chatbot_response = ask_llm(
                f"The student asked: '{user_input}'. "
                "Explain it clearly, like a math tutor for middle school students, step by step.",
                system_message="You are a knowledgeable math tutor explaining concepts."
            )
            print(f"Chatbot: {chatbot_response}\n")
            log_attempt(student_id, "N/A", user_input, "N/A", "explanation_asked", duration, help_requested_for_problem)

        time.sleep(1) # Small delay for better UX

# ==========================
# Run the combined chatbot
# ==========================
if __name__ == "__main__":
    combined_chatbot()