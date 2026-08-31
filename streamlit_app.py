import streamlit as st
import pandas as pd
import os
import json
from datetime import datetime
from pathlib import Path
import sys

# Add project path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'proyecto_agentes_de_pipeline_ml/src'))

from proyecto_agentes_de_pipeline_ml.crew import ProyectoAgentesDePipelineMl

# Configuración de página
st.set_page_config(
    page_title="CrewAI ML Pipeline",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)

# Título
st.title("🤖 CrewAI ML Pipeline Generator")
st.markdown("Genera automáticamente un pipeline completo de Machine Learning usando agentes de IA")

# Historial de ejecuciones (persistente en session_state)
if "execution_history" not in st.session_state:
    st.session_state.execution_history = []

if "current_output_folder" not in st.session_state:
    st.session_state.current_output_folder = None

# SIDEBAR - Configuración
with st.sidebar:
    st.header("⚙️ Configuración")
    
    # Uploader de CSV
    uploaded_file = st.file_uploader("📤 Sube tu CSV", type=["csv"])
    
    # O usar dataset de ejemplo
    use_example = st.checkbox("Usar dataset de ejemplo (viviendas)")
    
    if use_example:
        dataset_path = "proyecto_agentes_de_pipeline_ml/data/train.csv"
        st.info("✅ Usando dataset de ejemplo: House Prices")
        
        # Cargar para mostrar preview
        if os.path.exists(dataset_path):
            df_preview = pd.read_csv(dataset_path)
            target_options = df_preview.columns.tolist()
            target_variable = st.selectbox(
                "🎯 Selecciona variable target",
                target_options,
                index=target_options.index("SalePrice") if "SalePrice" in target_options else 0
            )
        else:
            st.error("❌ Dataset de ejemplo no encontrado")
            target_variable = None
    
    elif uploaded_file:
        # Guardar CSV subido
        uploaded_df = pd.read_csv(uploaded_file)
        dataset_path = f"uploaded_datasets/{uploaded_file.name}"
        os.makedirs("uploaded_datasets", exist_ok=True)
        uploaded_df.to_csv(dataset_path, index=False)
        
        st.success(f"✅ CSV subido: {uploaded_file.name}")
        st.write(f"Shape: {uploaded_df.shape}")
        
        # Selector de target
        target_options = uploaded_df.columns.tolist()
        target_variable = st.selectbox("🎯 Selecciona variable target", target_options)
    else:
        st.warning("⚠️ Por favor sube un CSV o usa el dataset de ejemplo")
        dataset_path = None
        target_variable = None
    
    st.divider()
    
    # Botón ejecutar
    st.subheader("Ejecución")
    execute_button = st.button("🚀 Ejecutar Pipeline", type="primary", use_container_width=True)

# CONTENIDO PRINCIPAL
tab1, tab2, tab3 = st.tabs(["🔄 Ejecución", "📊 Vista Previa", "📜 Historial"])

with tab1:
    if execute_button and dataset_path and target_variable:
        output_folder = f"pipeline_outputs/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        st.session_state.current_output_folder = output_folder
        
        st.subheader("▶️ Ejecutando Pipeline...")
        
        # Placeholder para logs
        logs_placeholder = st.empty()
        progress_placeholder = st.empty()
        
        try:
            # Capturar output
            import io
            from contextlib import redirect_stdout, redirect_stderr
            
            output_buffer = io.StringIO()
            error_buffer = io.StringIO()
            
            with st.spinner("⏳ Ejecutando agentes... esto puede tardar varios minutos"):
                # Ejecutar crew
                inputs = {
                    "dataset_path": dataset_path,
                    "target_variable": target_variable,
                    "output_folder": output_folder,
                }
                
                try:
                    result = ProyectoAgentesDePipelineMl().crew().kickoff(inputs=inputs)
                    
                    # Guardar en historial
                    execution_info = {
                        "timestamp": datetime.now().isoformat(),
                        "dataset": dataset_path,
                        "target": target_variable,
                        "output_folder": output_folder,
                        "status": "success",
                        "result": str(result)[:500]  # Primeros 500 caracteres
                    }
                    st.session_state.execution_history.append(execution_info)
                    
                    st.success("✅ Pipeline ejecutado exitosamente!")
                    
                    # Mostrar resultado
                    st.subheader("📋 Resultado")
                    st.text_area("Output del Crew:", value=str(result), height=200, disabled=True)
                    
                    # Listar archivos generados
                    if os.path.exists(output_folder):
                        st.subheader("📁 Archivos Generados")
                        generated_files = os.listdir(output_folder)
                        
                        cols = st.columns(len(generated_files))
                        for idx, file in enumerate(sorted(generated_files)):
                            with cols[idx]:
                                file_path = os.path.join(output_folder, file)
                                file_size = os.path.getsize(file_path) / 1024  # KB
                                
                                st.metric(file, f"{file_size:.1f} KB")
                                
                                # Botón descargar
                                with open(file_path, 'rb') as f:
                                    st.download_button(
                                        label=f"⬇️ Descargar {file}",
                                        data=f.read(),
                                        file_name=file,
                                        use_container_width=True
                                    )
                
                except Exception as e:
                    st.error(f"❌ Error durante ejecución: {str(e)}")
                    execution_info = {
                        "timestamp": datetime.now().isoformat(),
                        "dataset": dataset_path,
                        "target": target_variable,
                        "output_folder": output_folder,
                        "status": "error",
                        "error": str(e)
                    }
                    st.session_state.execution_history.append(execution_info)
        
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
    
    elif execute_button and not dataset_path:
        st.error("❌ Por favor carga un CSV o selecciona el dataset de ejemplo")
    elif execute_button and not target_variable:
        st.error("❌ Por favor selecciona la variable target")
    else:
        st.info("👆 Configura los parámetros en la barra izquierda y presiona 'Ejecutar Pipeline'")

with tab2:
    st.subheader("📊 Preview del Dataset")
    
    if use_example and os.path.exists("proyecto_agentes_de_pipeline_ml/data/train.csv"):
        df_preview = pd.read_csv("proyecto_agentes_de_pipeline_ml/data/train.csv")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Filas", df_preview.shape[0])
        with col2:
            st.metric("Columnas", df_preview.shape[1])
        with col3:
            st.metric("Missing Values", df_preview.isnull().sum().sum())
        
        st.dataframe(df_preview.head(10), use_container_width=True)
        
        st.subheader("Estadísticas")
        st.dataframe(df_preview.describe(), use_container_width=True)
    
    elif uploaded_file:
        df_preview = pd.read_csv(uploaded_file)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Filas", df_preview.shape[0])
        with col2:
            st.metric("Columnas", df_preview.shape[1])
        with col3:
            st.metric("Missing Values", df_preview.isnull().sum().sum())
        
        st.dataframe(df_preview.head(10), use_container_width=True)
        
        st.subheader("Estadísticas")
        st.dataframe(df_preview.describe(), use_container_width=True)
    else:
        st.info("⚠️ Sube un CSV o selecciona el dataset de ejemplo")

with tab3:
    st.subheader("📜 Historial de Ejecuciones")
    
    if st.session_state.execution_history:
        # Convertir a DataFrame para mostrar como tabla
        history_df = pd.DataFrame(st.session_state.execution_history)
        
        # Reordenar columnas
        history_df = history_df[["timestamp", "dataset", "target", "status"]]
        history_df["timestamp"] = pd.to_datetime(history_df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        
        st.dataframe(history_df, use_container_width=True)
        
        # Botón para limpiar historial
        if st.button("🗑️ Limpiar Historial"):
            st.session_state.execution_history = []
            st.rerun()
    else:
        st.info("📭 No hay ejecuciones aún")

# FOOTER
st.divider()
st.markdown("""
    <div style='text-align: center; color: #888; font-size: 12px;'>
    🤖 CrewAI ML Pipeline Generator | Powered by CrewAI + Streamlit + Ollama
    </div>
    """, unsafe_allow_html=True)
