FROM python:3.11-slim

WORKDIR /app

# Copiar proyecto
COPY . .

# Instalar dependencias
RUN pip install --no-cache-dir -r requirements.txt

# Exponer puerto para Gradio (HF Spaces)
EXPOSE 7860

# Ejecutar Gradio app
CMD ["python", "-m", "gradio", "app:demo"]