# 📘 Manual Completo: Laboratorio Visual de Machine Learning

> **Guía conceptual, técnica y de instalación** para comprender por qué nació este proyecto, qué utilidad aporta a estudiantes y equipos de trabajo, y cómo instalarlo paso a paso desde un archivo **ZIP** o desde **GitHub**.

- **Repositorio oficial:** `https://github.com/sevega/laboratorio-visual-ml`
- **Tecnologías utilizadas:** Python 3.10+, Streamlit, scikit-learn, pandas, matplotlib y numpy
- **Idioma:** 100% en español (interfaz, gráficas, explicaciones y comentarios del código)
- **Dependencias de datos externos:** Ninguna (todos los datasets se generan internamente con `random_state=42`)

---

## 📑 Índice de contenidos

1. [Capítulo 1: ¿Por qué se creó este programa?](#capítulo-1-por-qué-se-creó-este-programa)
2. [Capítulo 2: ¿Qué utilidad brinda y qué contiene?](#capítulo-2-qué-utilidad-brinda-y-qué-contiene)
3. [Capítulo 3: Requisitos previos](#capítulo-3-requisitos-previos)
4. [Capítulo 4: Instalación paso a paso usando el archivo ZIP](#capítulo-4-instalación-paso-a-paso-usando-el-archivo-zip)
5. [Capítulo 5: Instalación paso a paso desde GitHub](#capítulo-5-instalación-paso-a-paso-desde-github)
6. [Capítulo 6: Ruta recomendada de uso y aprendizaje](#capítulo-6-ruta-recomendada-de-uso-y-aprendizaje)
7. [Capítulo 7: Solución de problemas frecuentes (FAQ)](#capítulo-7-solución-de-problemas-frecuentes-faq)

---

## Capítulo 1: ¿Por qué se creó este programa?

Cuando una persona o un equipo de trabajo comienza a estudiar **Machine Learning (Aprendizaje Automático)** suele encontrarse con dos barreras muy frecuentes:

1. **Teoría demasiado abstracta:** libros o presentaciones llenos de fórmulas donde cuesta imaginar qué está haciendo realmente un algoritmo con los datos.
2. **Código tipo «caja negra»:** tutoriales donde se ejecutan tres líneas de Python y aparece un número de exactitud, pero el estudiante no ve cómo se dividieron los datos, qué forma tiene la frontera de decisión, dónde se equivoca el modelo ni cómo se mueven los centroides de un clustering.

El **Laboratorio Visual de Machine Learning** se creó precisamente para derribar esas dos barreras con una filosofía práctica:

- **Aprender viendo y experimentando:** cada concepto clave se acompaña de gráficas interactivas, controles deslizantes (sliders) y animaciones paso a paso.
- **Un mismo caso cotidiano para comparar ambos mundos:** en lugar de ejemplos inconexos, se utiliza un escenario comercial fácil de entender (**200 clientes de una tienda**), primero *con* historial de compra (Aprendizaje Supervisado) y luego *sin* etiqueta (Aprendizaje No Supervisado).
- **Cero fricción para empezar:** no requiere descargar bases de datos externas ni configurar servidores complejos; los datos se generan de manera reproducible dentro del mismo archivo `app.py`.
- **De consumidor a creador:** además de enseñar Machine Learning, el programa abre su propio código y explica cómo se construyó el portal web con Streamlit para que cualquier persona pueda crear sus propias herramientas después.

---

## Capítulo 2: ¿Qué utilidad brinda y qué contiene?

### 🎯 ¿Para qué sirve en la práctica?

- **Autoaprendizaje guiado:** ideal para comprender desde cero la diferencia entre clasificación (supervisado) y segmentación/clustering (no supervisado).
- **Capacitación interna en equipos de trabajo:** permite realizar demostraciones en vivo de 20 a 45 minutos para áreas de negocio, analítica, TI o dirección, sin necesidad de diapositivas estáticas.
- **Base didáctica de programación en Python:** sirve como referencia real y comentada en español para aprender a pensar un proyecto de datos, elegir el tipo correcto de gráfica en `matplotlib` y construir portales web con `Streamlit`.
- **Prototipado rápido:** incluye plantillas y ejercicios resueltos que pueden adaptarse directamente a archivos reales en Excel o CSV de la empresa.

### 🗂️ Recorrido por las 5 pestañas de la aplicación

| Pestaña | Qué enseña y qué puedes hacer |
| :--- | :--- |
| **🎯 1. Aprendizaje Supervisado** | Tabla interactiva (primeros 15, últimos 15 o los 200 clientes), explicación de etiquetas, división visual 80% entrenamiento / 20% prueba, comparación entre Regresión Logística y Árbol de Decisión, fronteras de decisión 2D, animación **«Entrenar paso a paso»**, matriz de confusión, exactitud, precisión, recall, tabla de errores y simulador de cliente nuevo con probabilidades. |
| **🧩 2. Aprendizaje No Supervisado** | Datos de 200 clientes sin etiqueta de compra, segmentación con K-Means, slider interactivo de `K` (2 a 6), animación **«Ver iteración por iteración»** del movimiento de centroides, gráfico del Método del Codo, descripción automática de cada grupo en palabras simples, Inercia y Coeficiente de Silueta. |
| **⚖️ 3. Comparación Final** | Tabla comparativa clara entre ambos paradigmas (datos, pregunta que responde, evaluación, ventajas, desventajas y ejemplos reales) más 3 preguntas interactivas de repaso con explicación. |
| **💻 4. Aprende del Código** | Mapa mental en 6 pasos para pensar un proyecto de ML, estructura interna de `app.py`, inspector de funciones reales en vivo, preparación de datos (sintéticos y CSV reales), patrón universal de `scikit-learn`, guía de por qué se eligió cada tipo de gráfica y 4 ejercicios progresivos con solución comentada. |
| **🌐 5. Cómo se creó este Portal Web** | Cómo funciona Streamlit sin HTML ni JavaScript, los 7 ladrillos con los que se armó el portal, laboratorio en vivo (código a la izquierda y componente funcionando a la derecha) y plantilla lista para crear tu primera app web en 5 minutos. |

### 📁 Estructura de archivos del proyecto

| Archivo | Función |
| :--- | :--- |
| `app.py` | Código fuente completo de la aplicación web en Streamlit (un solo archivo autocontenido). |
| `requirements.txt` | Lista de librerías de Python requeridas (`streamlit`, `scikit-learn`, `pandas`, `matplotlib`, `numpy`). |
| `Instalar_Dependencias.bat` | Instalador automático de un clic para Windows (crea el entorno virtual `.venv` e instala las librerías). |
| `Iniciar_Laboratorio_ML.vbs` | Lanzador silencioso para Windows: arranca el servicio sin abrir consola negra y abre el navegador en `http://localhost:8501`. |
| `Detener_Laboratorio_ML.vbs` | Detiene limpiamente el proceso en segundo plano de esta aplicación sin cerrar otros programas de Python. |
| `README.md` | Resumen ejecutivo para la portada de GitHub. |
| `MANUAL_LABORATORIO_ML.md` | Este manual completo de uso e instalación. |
| `.gitignore` | Indica a Git qué archivos temporales o locales no deben subirse a GitHub (`.venv`, logs, cachés). |

---

## Capítulo 3: Requisitos previos

Antes de instalar el programa en una computadora nueva (por ZIP o por GitHub), asegúrate de contar con lo siguiente:

### 1. Python 3.10 o superior (Obligatorio)
1. Descarga Python desde [https://www.python.org/downloads/](https://www.python.org/downloads/).
2. Durante la instalación en Windows, **marca obligatoriamente la casilla**:
   - ✅ **`Add python.exe to PATH`** *(aparece en la parte inferior de la primera pantalla del instalador)*.
3. Para verificar que quedó bien instalado, abre **PowerShell** o **Símbolo del sistema (CMD)** y ejecuta:
   ```powershell
   python --version
   ```
   Deberías ver algo similar a `Python 3.12.10`.

### 2. Conexión a internet (solo durante la primera instalación)
Se necesita únicamente una vez para que `pip` descargue las librerías indicadas en `requirements.txt`. Una vez instalado, el laboratorio funciona **100% sin internet**.

### 3. Git (solo si instalarás clonando desde GitHub)
Si vas a usar `git clone`, descarga Git desde [https://git-scm.com/downloads](https://git-scm.com/downloads). Si prefieres no instalar Git, puedes descargar el ZIP directamente desde la página de GitHub.

---

## Capítulo 4: Instalación paso a paso usando el archivo ZIP

Este método es el más rápido para compartir el proyecto por correo, Teams, Slack o memoria USB.

### Paso 1: Descomprimir el archivo ZIP
1. Guarda el archivo **`ml-visual-app.zip`** en una carpeta permanente de tu computadora (por ejemplo, en `Documentos` o en el `Escritorio`).
2. Haz **clic derecho** sobre `ml-visual-app.zip` → selecciona **«Extraer todo...»** y confirma.
3. Entra a la carpeta descomprimida **`ml-visual-app`**.

> ⚠️ **Importante:** No intentes ejecutar los archivos haciendo doble clic *adentro* del archivo comprimido `.zip`. Debes descomprimirlo primero.

### Paso 2: Instalar las librerías (solo la primera vez)
1. Dentro de la carpeta `ml-visual-app`, haz doble clic en **`Instalar_Dependencias.bat`**.
2. Se abrirá una ventana negra temporal que hará dos tareas automáticamente:
   - `[1/2]` Crear un entorno virtual aislado llamado `.venv` (para no modificar ni desordenar tu Python global).
   - `[2/2]` Instalar `streamlit`, `scikit-learn`, `pandas`, `matplotlib` y `numpy` desde `requirements.txt`.
3. Espera 1 a 2 minutos hasta ver el mensaje:
   `LISTO! Instalacion completada correctamente.`
4. Presiona cualquier tecla para cerrar el instalador.

### Paso 3: Iniciar el Laboratorio (sin ventana de consola)
1. Haz doble clic en **`Iniciar_Laboratorio_ML.vbs`**.
2. No verás ninguna ventana negra abierta: el servicio arrancará en segundo plano y, tras unos segundos, abrirá automáticamente tu navegador en:
   `http://localhost:8501`
3. Si vuelves a hacer doble clic mientras ya está activo, no duplica el proceso: simplemente vuelve a abrir la pestaña en tu navegador.

> 💡 **Tip para el Escritorio:** Puedes hacer **clic derecho** sobre `Iniciar_Laboratorio_ML.vbs` → **«Enviar a → Escritorio (crear acceso directo)»** (y lo mismo con `Detener_Laboratorio_ML.vbs`) para lanzarlo cómodamente desde tu Escritorio manteniendo la carpeta ordenada en `Documentos`.

### Paso 4: Detener el servicio al terminar
Cuando cierres el navegador, el servicio de Streamlit sigue activo en segundo plano hasta que lo detengas o apagues la computadora. Para cerrarlo limpiamente:
- Haz doble clic en **`Detener_Laboratorio_ML.vbs`**.
- Aparecerá un mensaje confirmando: *"El Laboratorio Visual de Machine Learning se detuvo correctamente."*

### Alternativa manual (si tu empresa bloquea archivos `.bat` o `.vbs`)
Abre **PowerShell** dentro de la carpeta descomprimida `ml-visual-app` y ejecuta:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Para detenerlo en modo manual, presiona **`Ctrl + C`** dentro de la terminal.

---

## Capítulo 5: Instalación paso a paso desde GitHub

El repositorio oficial del proyecto está en:
`https://github.com/sevega/laboratorio-visual-ml`

Tienes **tres formas** de usarlo desde GitHub según tu perfil técnico:

### Opción A: Clonar con Git (recomendada si quieres recibir actualizaciones fácilmente)

Abre **PowerShell** (Windows) o **Terminal** (Mac/Linux) en la carpeta donde quieras guardar el proyecto y ejecuta:

```powershell
# 1. Clonar el repositorio desde GitHub
git clone https://github.com/sevega/laboratorio-visual-ml.git

# 2. Entrar a la carpeta del proyecto
cd laboratorio-visual-ml

# 3. Crear y activar el entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# (En Mac o Linux usa: source .venv/bin/activate)

# 4. Instalar las dependencias
pip install -r requirements.txt

# 5. Ejecutar la aplicación
streamlit run app.py
```

*(En Windows, después de ejecutar el paso 1, también puedes simplemente hacer doble clic en `Instalar_Dependencias.bat` y luego en `Iniciar_Laboratorio_ML.vbs` exactamente como en el Capítulo 4).*

#### 🔄 Cómo actualizar cuando haya nuevas mejoras en GitHub
Cuando el autor publique nuevas mejoras en el repositorio, solo ejecuta dentro de la carpeta del proyecto:
```powershell
git pull origin main
```

### Opción B: Descargar desde GitHub sin instalar Git
1. Abre en tu navegador: `https://github.com/sevega/laboratorio-visual-ml`
2. Haz clic en el botón verde **`<> Code`**.
3. Selecciona **`Download ZIP`**.
4. Descomprime el archivo y sigue los pasos del **Capítulo 4** (`Instalar_Dependencias.bat` → `Iniciar_Laboratorio_ML.vbs`).

### Opción C: Publicarlo en la nube gratis (para compañeros que no tienen Python)
Si quieres que tus compañeros entren con un simple enlace web sin instalar nada:
1. Entra a [https://share.streamlit.io/](https://share.streamlit.io/) e inicia sesión con GitHub.
2. Haz clic en **«Create app»** → elige el repositorio `sevega/laboratorio-visual-ml`, rama `main` y archivo principal `app.py`.
3. Pulsa **«Deploy»**. En 1–2 minutos Streamlit generará una URL pública (o privada por correo) que funciona en cualquier navegador.

---

## Capítulo 6: Ruta recomendada de uso y aprendizaje

Si vas a estudiar por tu cuenta o guiar una sesión de 40 minutos con tu equipo, esta es la secuencia sugerida:

1. **Minutos 0–12 (Pestaña 1 — Supervisado):**
   - Cambia la vista de la tabla (`Primeros 15`, `Últimos 15`, `Todos (200)`) para entender qué es una característica y qué es la etiqueta `Compró`.
   - Observa la división 80/20 y compara la frontera recta (Regresión Logística) frente a la frontera escalonada (Árbol de Decisión).
   - Pulsa **«▶️ Entrenar paso a paso»** y luego juega con los sliders del simulador de cliente nuevo.
2. **Minutos 12–22 (Pestaña 2 — No Supervisado):**
   - Comprueba que desapareció la columna `Compró`.
   - Prueba `K = 2`, `K = 4` y `K = 6` y observa cómo cambia el Método del Codo y el Coeficiente de Silueta.
   - Pulsa **«▶️ Ver iteración por iteración»** para ver cómo viajan los centroides hasta estabilizarse.
3. **Minutos 22–28 (Pestaña 3 — Comparación):**
   - Repasa la tabla resumen y responde las 3 preguntas de autoevaluación.
4. **Minutos 28–40 (Pestañas 4 y 5 — Código y Portal Web):**
   - Explora el inspector de funciones reales, intenta el Ejercicio 1 y 2, y prueba el laboratorio en vivo de componentes de Streamlit para preparar tu propia app.

---

## Capítulo 7: Solución de problemas frecuentes (FAQ)

### 1. «`python` no se reconoce como un comando interno o externo»
- **Causa:** Python no está instalado o no se marcó *"Add Python to PATH"* durante la instalación.
- **Solución:** Ejecuta nuevamente el instalador de Python, elige *Modify* o reinstala asegurándote de marcar **`Add python.exe to PATH`**, y abre una terminal nueva.

### 2. PowerShell muestra error de permisos al ejecutar `.\.venv\Scripts\Activate.ps1`
- **Causa:** Windows restringe por defecto la ejecución de scripts de PowerShell.
- **Solución:** Ejecuta este comando una sola vez en PowerShell:
  ```powershell
  Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
  ```
  O bien, ejecuta Streamlit directamente sin activar el entorno usando:
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run app.py
  ```

### 3. Hice doble clic en `Iniciar_Laboratorio_ML.vbs` y salió aviso de que tardó demasiado
- **Causa habitual:** Falta ejecutar `Instalar_Dependencias.bat` por primera vez, o algún antivirus tardó un poco más en analizar el arranque inicial.
- **Solución:**
  1. Asegúrate de haber ejecutado **`Instalar_Dependencias.bat`** primero.
  2. Abre el archivo **`streamlit_servicio.log`** (creado en la misma carpeta del proyecto) con el Bloc de notas para ver el mensaje exacto del error.

### 4. Windows muestra una advertencia de seguridad al abrir `.bat` o `.vbs`
- **Causa:** Windows SmartScreen alerta al ejecutar scripts descargados desde internet o correo.
- **Solución:** Haz clic en **«Más información» → «Ejecutar de todas formas»** (o clic derecho en el archivo → **Propiedades** → marcar **Desbloquear** → Aceptar). Si tu computadora corporativa bloquea `.vbs`, utiliza el comando manual `streamlit run app.py` del Capítulo 4.

### 5. El puerto `8501` ya está ocupado por otra aplicación de Streamlit
- **Solución:** Detén primero la otra instancia (o ejecuta `Detener_Laboratorio_ML.vbs`), o inicia esta aplicación en otro puerto:
  ```powershell
  streamlit run app.py --server.port 8502
  ```
