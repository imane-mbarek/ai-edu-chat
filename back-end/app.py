import sys
from flask import Flask, request, jsonify
from flask_cors import CORS
from paths import GENERATIVE_AI_DIR

# Add Generative_AI folder to path
if GENERATIVE_AI_DIR not in sys.path:
    sys.path.append(GENERATIVE_AI_DIR)

try:
    from chat import ask_llm, find_closest_problem, generate_problem, clean_text
except ModuleNotFoundError as e:
    raise RuntimeError(f"❌ Could not import from chat.py in {GENERATIVE_AI_DIR}. Full error: {e}")

app = Flask(__name__)
CORS(app)

@app.route('/api/chat', methods=['POST'])
def chat_api():
    data = request.get_json()
    user_message = data.get("message", "")
    student_id = data.get("student_id", "student1")

    try:
        # Handle empty message
        if not user_message.strip():
            return jsonify({"reply": "⚠️ Please enter a message."}), 400

        # Find related math problem
        matched_row, score = find_closest_problem(user_message)
        if matched_row and score > 0.6:
            context = (
                f"Problem: {matched_row['problem']}\n"
                f"Answer: {matched_row['answer']}\n"
                f"Hint: {matched_row['hint']}"
            )
            prompt = clean_text(
                f"Student said: '{user_message}'. Use this context:\n{context}\n"
                "Explain the problem and steps in a friendly way."
            )
        else:
            prompt = f"Student said: '{user_message}'. Respond as a friendly math tutor."

        reply = ask_llm(prompt)
        return jsonify({"reply": reply})

    except Exception as e:
        return jsonify({"reply": f"⚠️ Error in chatbot logic: {str(e)}"}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
