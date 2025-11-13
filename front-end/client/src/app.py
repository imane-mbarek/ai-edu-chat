import sys
import os
from flask import Flask, request, jsonify
from flask_cors import CORS

# --- Import paths ---
from paths import GENERATIVE_AI_DIR

# Add Generative_AI to sys.path for import
if GENERATIVE_AI_DIR not in sys.path:
    sys.path.append(GENERATIVE_AI_DIR)

# --- Import chatbot logic ---
from chat import ask_llm, find_closest_problem, generate_problem, clean_text

app = Flask(__name__)
CORS(app)

# 🧠 Flask route to handle chat requests
@app.route("/api/chat", methods=["POST"])
def chat_api():
    data = request.get_json()
    user_message = data.get("message", "")
    student_id = data.get("student_id", "student1")

    try:
        # Simple logic — you can customize later
        matched_row, score = find_closest_problem(user_message)
        if matched_row and score > 0.6:
            context = f"Problem: {matched_row['problem']}\nAnswer: {matched_row['answer']}\nHint: {matched_row['hint']}"
            reply = ask_llm(clean_text(f"Student asked: '{user_message}'. Use this context:\n{context}\nExplain in a friendly way."))
        else:
            reply = ask_llm(f"Student said: '{user_message}'. Reply as a math tutor.")
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"reply": f"⚠️ Error: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
