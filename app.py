import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import gradio as gr
import pandas as pd
from io import StringIO

MODEL_NAME = "google/flan-t5-large"

print("Loading model in float16...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)

def load_prompt_template():
    with open("prompts/few_shot_template.txt", "r", encoding="utf-8") as f:
        return f.read()

PROMPT_TEMPLATE = load_prompt_template()

def analyze_message(user_message: str) -> str:
    if not user_message.strip():
        return "Veuillez entrer un message."
    
    prompt = PROMPT_TEMPLATE.format(user_message=user_message)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            temperature=0.1,
            do_sample=False,
            num_beams=1
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

def batch_analyze(file):
    if file is None:
        return "Veuillez uploader un fichier CSV avec une colonne 'message'."
    
    df = pd.read_csv(file.name)
    if "message" not in df.columns:
        return "Le fichier doit contenir une colonne nommée 'message'."
    
    results = []
    for msg in df["message"]:
        analysis = analyze_message(str(msg))
        results.append(analysis)
    
    df["analyse"] = results
    
    # Filter high risk for emergency report
    high_risk = df[df["analyse"].str.contains("High", na=False)]
    
    csv_buffer = StringIO()
    high_risk.to_csv(csv_buffer, index=False)
    return csv_buffer.getvalue(), df.to_markdown()

# Gradio Interface
with gr.Blocks(theme=gr.themes.Soft(), title="SafeCampus AI") as demo:
    gr.Markdown("""
    # SafeCampus AI
    ### Outil d'aide à la détection précoce de détresse psychologique pour les étudiants
    
    **Disclaimer**: Cet outil est une aide à la décision pour les professionnels. Il ne remplace pas un avis médical ou psychologique.
    """)
    
    with gr.Tab("Analyse Individuelle"):
        msg_input = gr.Textbox(label="Message de l'étudiant", lines=5, placeholder="Collez ici le message de l'étudiant...")
        analyze_btn = gr.Button("Analyser", variant="primary")
        output = gr.Textbox(label="Analyse", lines=8)
        analyze_btn.click(analyze_message, inputs=msg_input, outputs=output)
    
    with gr.Tab("Mode Admin (Batch)"):
        gr.Markdown("Uploadez un CSV avec une colonne `message` pour générer un rapport d'urgences.")
        file_input = gr.File(label="Fichier CSV", file_types=[".csv"])
        batch_btn = gr.Button("Générer Rapport", variant="primary")
        csv_output = gr.File(label="Rapport Urgences (CSV)")
        preview = gr.Markdown()
        batch_btn.click(batch_analyze, inputs=file_input, outputs=[csv_output, preview])

if __name__ == "__main__":
    demo.launch(share=True)
