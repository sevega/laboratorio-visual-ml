# 🧠 Laboratorio Visual de Machine Learning

Aplicación interactiva en **Python + Streamlit** diseñada para aprender de forma visual y paso a paso cómo funciona el **Aprendizaje Supervisado**, el **Aprendizaje No Supervisado**, el código interno y cómo construir portales web con Streamlit.

No requiere descargar datasets externos ni archivos CSV: todos los datos de ejemplo se generan internamente con `scikit-learn` (`random_state=42`) para que los resultados sean 100% reproducibles.

> 📘 **¿Quieres la guía completa?** Consulta el **[Manual Completo del Laboratorio (`MANUAL_LABORATORIO_ML.md`)](./MANUAL_LABORATORIO_ML.md)** con el porqué del proyecto, su utilidad, la instalación detallada por ZIP y por GitHub, y solución de problemas frecuentes.

---

## 📚 Qué incluye la aplicación

1. **🎯 1. Aprendizaje Supervisado:** clasificación de 200 clientes (`Compró`: Sí / No), tabla con vista de primeros 15 / últimos 15 / todos, división visual 80/20, comparación entre Regresión Logística y Árbol de Decisión, fronteras de decisión, animación **«Entrenar paso a paso»**, matriz de confusión, exactitud, precisión, recall, inspección de errores y simulador de cliente nuevo.
2. **🧩 2. Aprendizaje No Supervisado:** clustering con K-Means sobre 200 clientes sin etiqueta, slider de `K` (2 a 6), animación **«Ver iteración por iteración»**, Método del Codo, interpretación automática de grupos en palabras simples, Inercia y Coeficiente de Silueta.
3. **⚖️ 3. Comparación Final:** tabla comparativa completa y 3 preguntas interactivas de repaso.
4. **💻 4. Aprende del Código:** mapa mental de ML, arquitectura de `app.py`, inspector de código en vivo, explicación de datos, clasificación y por qué se eligió cada tipo de gráfica, más 4 ejercicios prácticos con solución.
5. **🌐 5. Cómo se creó este Portal Web:** explicación práctica de Streamlit, los 7 ladrillos del portal, laboratorio interactivo en vivo y plantilla mínima para crear tu propia app.

---

## 🚀 Cómo ejecutarlo en Windows (forma rápida con doble clic)

Requisitos: tener **Python 3.10 o superior** instalado (marcar *"Add Python to PATH"* durante la instalación).

1. Descarga o descomprime esta carpeta en tu computadora.
2. Haz doble clic en **`Instalar_Dependencias.bat`** *(solo la primera vez; crea el entorno virtual `.venv` e instala las librerías necesarias)*.
3. Haz doble clic en **`Iniciar_Laboratorio_ML.vbs`** → iniciará el servicio en segundo plano sin dejar consolas abiertas y abrirá tu navegador en `http://localhost:8501`.
4. Cuando termines de usarlo, haz doble clic en **`Detener_Laboratorio_ML.vbs`** para detener el servicio.

---

## 💻 Cómo ejecutarlo desde terminal (Windows, Mac o Linux)

```bash
# 1. Crear entorno virtual (opcional pero recomendado)
python -m venv .venv

# 2. Activar entorno virtual
# En Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# En Mac / Linux:
# source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Iniciar la aplicación
streamlit run app.py
```

---

## ☁️ Publicarlo gratis en internet (sin que tus compañeros instalen nada)

Una vez subido este repositorio a **GitHub**:
1. Entra a [share.streamlit.io](https://share.streamlit.io/) e inicia sesión con tu cuenta de GitHub.
2. Haz clic en **Create app** → elige este repositorio, rama `main` y archivo principal `app.py`.
3. Pulsa **Deploy** y en 1–2 minutos tendrás un enlace web público o privado para compartir directamente con tu equipo.
