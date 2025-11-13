import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

MATH_DATASET_CSV = os.path.join(
    ROOT_DIR, "data", "math_chatbot_dataset_5000.csv"
)
GENERATIVE_AI_DIR = os.path.join(
    ROOT_DIR,"Generative_AI"
)
