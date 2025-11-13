import os

# Base directory of the project
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Dataset paths
MATH_DATASET_CSV = os.path.join(BASE_DIR,  "data", "math_chatbot_dataset_5000.csv")
GENERATIVE_AI_DIR = os.path.join(BASE_DIR, "Generative_AI","chat.py")

