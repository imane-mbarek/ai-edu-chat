import pandas as pd
from mathbert import is_answer_correct

# Load dataset
df = pd.read_csv("math_dataset_with_rules.csv")

def ask_question():
    row = df.sample(1).iloc[0]
    return row["problem"], row["answer"], row["hint"]

def classify_intent(user_input: str) -> str:
    text = user_input.lower()
    if any(w in text for w in ["hint", "help", "clue"]):
        return "ask_hint"
    if any(w in text for w in ["solution", "steps", "show"]):
        return "ask_solution"
    return "answer_attempt"

def chatbot():
    print("🤖 Math Tutor Bot — powered by MathBERT 🎓")
    print("Type 'quit' to exit.\n")

    while True:
        problem, answer, hint = ask_question()
        print(f"📝 Problem:\n{problem}\n")

        while True:
            user_input = input("👉 Your Answer: ").strip()

            if user_input.lower() == "quit":
                print("👋 Goodbye!")
                return

            intent = classify_intent(user_input)

            if intent in ["ask_hint", "ask_solution"]:
                print(f"💡 Hint: {hint}\n")
                continue

            if is_answer_correct(user_input, answer):
                print("✅ Correct! 🎉")
            else:
                print("❌ Incorrect.")
                print("✅ Correct Answer:", answer)

            print("\n" + "-" * 30 + "\n")
            break

if __name__ == "__main__":
    chatbot()
