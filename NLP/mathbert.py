from transformers import BertTokenizer, BertModel
import torch
from torch.nn.functional import cosine_similarity
from word2number import w2n
import re

print("🔄 Loading MathBERT model (this may take a moment)...")
tokenizer = BertTokenizer.from_pretrained("tbs17/MathBERT", output_hidden_states=True)
model = BertModel.from_pretrained("tbs17/MathBERT")
model.eval()

def normalize_answer(text: str):
    text = text.lower().strip()
    text = re.sub(r"x\s*=\s*", "", text)  # Remove "x = 6"
    
    match = re.search(r"-?\d+(\.\d+)?", text)
    if match:
        return match.group(0)
    
    try:
        return str(w2n.word_to_num(text))
    except:
        return text

def eval_numeric_expression(text):
    text = text.replace("×", "*").replace("^", "**")
    text = re.sub(r"[^\d\+\-\*\/\.\(\) ]", "", text)
    try:
        return str(eval(text))
    except:
        return None

def get_embedding(text: str) -> torch.Tensor:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze(0)

def is_answer_correct(user_input: str, correct_answer: str, threshold: float = 0.75) -> bool:
    user_norm = normalize_answer(user_input)
    correct_norm = normalize_answer(correct_answer)

    if user_norm == correct_norm:
        return True

    user_eval = eval_numeric_expression(user_norm)
    correct_eval = eval_numeric_expression(correct_norm)
    if user_eval is not None and correct_eval is not None:
        if user_eval == correct_eval:
            return True

    emb1 = get_embedding(user_norm)
    emb2 = get_embedding(correct_norm)
    sim = cosine_similarity(emb1.unsqueeze(0), emb2.unsqueeze(0)).item()
    return sim >= threshold
