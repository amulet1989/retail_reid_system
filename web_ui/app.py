import streamlit as st
import requests
import os
from PIL import Image
import io

# Configuración de página
st.set_page_config(page_title="Retail ReID System", page_icon="🛒", layout="wide")

# URL del API Gateway (definida en docker-compose)
API_URL = os.getenv("API_URL", "http://api_gateway:8000")
BASE_API = f"{API_URL}/api/v1"

st.title("🛒 Retail Product Re-Identification")
st.markdown("Panel de control para ingesta de catálogo y clasificación de crops mediante ReID.")

# Dividimos la UI en dos pestañas
tab_ingest, tab_predict = st.tabs(["📥 Ingesta de Catálogo", "🔍 Clasificación (Predicción)"])

# ---------------------------------------------------------
# PESTAÑA 1: INGESTA (Poblar la Base de Datos)
# ---------------------------------------------------------
with tab_ingest:
    st.header("Agregar Nuevo Producto al Catálogo")
    st.markdown("Sube una imagen de referencia clara del producto (preferiblemente sin fondo o el crop exacto).")
    
    col1, col2 = st.columns(2)
    
    with col1:
        sku = st.text_input("SKU del Producto", placeholder="Ej: COCA-ZERO-500ML")
        name = st.text_input("Nombre del Producto", placeholder="Ej: Coca-Cola Zero 500ml")
        category = st.text_input("Categoría", placeholder="Ej: Bebidas")
        uploaded_file = st.file_uploader("Sube el crop del producto", type=["jpg", "jpeg", "png"], key="ingest")
        
    with col2:
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Previsualización", use_column_width=True)
            
    if st.button("Procesar y Guardar en DB", type="primary"):
        if not sku or not name or not uploaded_file:
            st.warning("⚠️ SKU, Nombre e Imagen son obligatorios.")
        else:
            with st.spinner("Extrayendo embeddings y guardando..."):
                try:
                    # Preparamos el multipart/form-data
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    data = {"sku": sku, "name": name, "category": category}
                    
                    response = requests.post(f"{BASE_API}/ingest/", data=data, files=files)
                    
                    if response.status_code == 200:
                        res_json = response.json()
                        st.success(f"✅ Producto '{res_json['name']}' (ID: {res_json['id']}) guardado exitosamente.")
                    else:
                        st.error(f"❌ Error en la API: {response.text}")
                except Exception as e:
                    st.error(f"Error de conexión con el API Gateway: {e}")

# ---------------------------------------------------------
# PESTAÑA 2: PREDICCIÓN (Testear el ReID)
# ---------------------------------------------------------
with tab_predict:
    st.header("Identificar un Producto (Inferencia)")
    st.markdown("Sube un crop detectado por las cámaras para buscar su coincidencia en la base de datos.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        query_file = st.file_uploader("Sube el crop a identificar", type=["jpg", "jpeg", "png"], key="predict")
        
        if query_file is not None:
            image_query = Image.open(query_file)
            st.image(image_query, caption="Crop de entrada", use_column_width=True)
            
            if st.button("Buscar Coincidencia (ReID)", type="primary"):
                with st.spinner("Ejecutando DINOv2 y buscando en Qdrant..."):
                    try:
                        files = {"file": (query_file.name, query_file.getvalue(), query_file.type)}
                        response = requests.post(f"{BASE_API}/predict/", files=files)
                        
                        if response.status_code == 200:
                            result = response.json()
                            st.success("✅ ¡Producto Identificado!")
                            st.json({
                                "SKU Match": result["sku"],
                                "Nombre": result["name"],
                                "Confianza (Distancia)": round(result["confidence_score"], 4),
                                "Tipo de Match": result["match_type"]
                            })
                        elif response.status_code == 404:
                            st.warning("⚠️ No se encontró ninguna coincidencia con suficiente confianza en la base de datos.")
                        else:
                            st.error(f"❌ Error en la API: {response.text}")
                    except Exception as e:
                        st.error(f"Error de conexión con el API Gateway: {e}")