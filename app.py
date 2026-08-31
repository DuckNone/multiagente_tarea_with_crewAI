import gradio as gr
import pandas as pd
import os
from dotenv import load_dotenv
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'proyecto_agentes_de_pipeline_ml/src'))

from proyecto_agentes_de_pipeline_ml.crew import ProyectoAgentesDePipelineMl
load_dotenv()

def run_pipeline(csv_file, target_variable):
    """Ejecuta el pipeline de ML completo"""
    try:
        # Manejo robusto de la ruta del archivo subido en Gradio
        if csv_file is None:
            file_path = None
        else:
            file_path = csv_file if isinstance(csv_file, str) else getattr(csv_file, 'name', None)
        
        if file_path is None and not os.path.exists("proyecto_agentes_de_pipeline_ml/data/train.csv"):
            return "❌ Por favor sube un CSV o usa el dataset de ejemplo."

        # Si no hay archivo subido, usar dataset de ejemplo
        dataset_path = file_path if file_path is not None else "proyecto_agentes_de_pipeline_ml/data/train.csv"
        
        # Leer el archivo con pandas para verificar columnas
        df = pd.read_csv(dataset_path)
        columns = list(df.columns)
        
        if not target_variable or target_variable not in columns:
            return f"❌ La variable objetivo '{target_variable}' no existe en el dataset. Columnas disponibles: {columns}"

        # Configurar entradas para CrewAI (incluyendo output_folder requerido por las tareas)
        inputs = {
            'dataset_path': dataset_path,
            'target_variable': target_variable,
            'output_folder': 'output'
        }
        
        # Ejecutar el Crew
        result = ProyectoAgentesDePipelineMl().crew().kickoff(inputs=inputs)
        return str(result)
        
    except Exception as e:
        return f"❌ Error al ejecutar el pipeline: {str(e)}"

# Interfaz de Gradio limpia y compatible con versiones recientes
with gr.Blocks(title="CrewAI ML Pipeline - Hugging Face") as demo:
    gr.Markdown("# 🤖 CrewAI Multi-Agent Machine Learning Pipeline")
    gr.Markdown("Sube tu dataset en formato CSV, indica la variable objetivo y deja que los agentes colaboren para entrenar y evaluar el modelo.")
    
    with gr.Row():
        with gr.Column():
            csv_input = gr.File(label="Sube tu archivo CSV", file_types=[".csv"])
            target_input = gr.Textbox(label="Variable Objetivo (Target)", placeholder="ej. survived, price, target...")
            submit_btn = gr.Button("🚀 Ejecutar Pipeline de Agentes", variant="primary")
            
        with gr.Column():
            output_box = gr.Textbox(label="Resultados del Pipeline", lines=20)

    submit_btn.click(
        fn=run_pipeline,
        inputs=[csv_input, target_input],
        outputs=output_box
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), server_name="0.0.0.0", server_port=7860)