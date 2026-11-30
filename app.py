# ==============================================================================
# LABORATORIO VISUAL DE MACHINE LEARNING CON STREAMLIT
# ==============================================================================
# Este programa enseña de forma visual, interactiva y paso a paso la diferencia
# entre:
#   1. Aprendizaje Supervisado (Clasificación: Regresión Logística y Árbol)
#   2. Aprendizaje No Supervisado (Clustering: K-Means)
#   3. Comparación Final y autoevaluación
#   4. Aprende del Código (arquitectura, datos, modelos, gráficas y ejercicios)
#   5. Cómo se creó este Portal Web (guía práctica de Streamlit desde cero)
#
# Bibliotecas permitidas: Streamlit, scikit-learn, pandas, matplotlib y numpy.
# Todos los datos se generan internamente con semilla fija (reproducibles).
# ==============================================================================

import inspect
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import streamlit as st

from sklearn.datasets import make_classification, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    log_loss,
    silhouette_score,
)

# ------------------------------------------------------------------------------
# CONFIGURACIÓN GENERAL DE LA PÁGINA
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Laboratorio Visual de Machine Learning",
    page_icon="🧠",
    layout="wide",
)

# Semilla global fija para que los resultados sean 100% reproducibles
SEMILLA = 42

# Estilos suaves para mejorar la legibilidad de tarjetas y cajas explicativas
st.markdown(
    """
    <style>
    .caja-profe {
        background-color: #f0f6ff;
        border-left: 5px solid #2563eb;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 14px;
        color: #1e293b;
    }
    .caja-alerta {
        background-color: #fff7ed;
        border-left: 5px solid #ea580c;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 14px;
        color: #1e293b;
    }
    .caja-exito {
        background-color: #ecfdf5;
        border-left: 5px solid #059669;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 14px;
        color: #1e293b;
    }
    .tarjeta-grupo {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 12px 15px;
        margin-bottom: 10px;
        color: #0f172a;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# FUNCIONES DE UTILIDAD Y GENERACIÓN DE DATOS SINTÉTICOS
# ==============================================================================
def escalar_a_rango(valores: np.ndarray, minimo: float, maximo: float) -> np.ndarray:
    """
    Reescala linealmente un arreglo numérico para que quede dentro del rango
    [minimo, maximo], conservando la forma y las relaciones de los datos.
    """
    v_min = np.min(valores)
    v_max = np.max(valores)
    if v_max - v_min == 0:
        return np.full_like(valores, (minimo + maximo) / 2.0, dtype=float)
    normalizado = (valores - v_min) / (v_max - v_min)
    return minimo + normalizado * (maximo - minimo)


@st.cache_data
def generar_datos_supervisados(n_clientes: int = 200, semilla: int = SEMILLA) -> pd.DataFrame:
    """
    Genera un dataset sintético de 200 clientes para Aprendizaje Supervisado
    usando make_classification de scikit-learn.

    Características (X):
      - Edad (años)
      - Ingreso mensual ($)
      - Visitas al mes

    Etiqueta (y):
      - Compró: "Sí" (1) o "No" (0)
    """
    X_raw, y = make_classification(
        n_samples=n_clientes,
        n_features=3,
        n_informative=3,
        n_redundant=0,
        n_clusters_per_class=1,
        class_sep=1.2,
        flip_y=0.06,  # Pequeño porcentaje de ruido realista para que haya casos difíciles
        random_state=semilla,
    )

    # Orientamos Ingreso y Visitas para que, de forma intuitiva, valores mayores
    # tiendan a asociarse con una mayor probabilidad de compra.
    col_edad = X_raw[:, 0].copy()
    col_ingreso = X_raw[:, 1].copy()
    col_visitas = X_raw[:, 2].copy()

    if np.corrcoef(col_ingreso, y)[0, 1] < 0:
        col_ingreso = -col_ingreso
    if np.corrcoef(col_visitas, y)[0, 1] < 0:
        col_visitas = -col_visitas

    # Transformamos a escalas realistas de clientes de una tienda
    edad = np.round(escalar_a_rango(col_edad, 18, 68)).astype(int)
    ingreso = np.round(escalar_a_rango(col_ingreso, 700, 5600), -1).astype(int)
    visitas = np.round(escalar_a_rango(col_visitas, 1, 24)).astype(int)

    df = pd.DataFrame(
        {
            "Cliente_ID": [f"C-{i + 1:03d}" for i in range(n_clientes)],
            "Edad": edad,
            "Ingreso mensual ($)": ingreso,
            "Visitas al mes": visitas,
            "Compró": np.where(y == 1, "Sí", "No"),
            "Compró_num": y.astype(int),
        }
    )
    return df


@st.cache_data
def generar_datos_no_supervisados(n_clientes: int = 200, semilla: int = SEMILLA) -> pd.DataFrame:
    """
    Genera un dataset sintético de 200 clientes SIN etiqueta usando make_blobs
    de scikit-learn.

    Se definen 4 centros base para que existan perfiles de consumo claros y el
    método del codo (Elbow Method) muestre un quiebre didáctico en K = 4.
    """
    # Centros en espacio latente: [Edad, Ingreso mensual, Gasto anual]
    centros_latentes = np.array(
        [
            [-1.7, -1.5, 1.7],   # Jóvenes con ingreso bajo y gasto alto
            [-1.1, 1.6, 1.6],    # Jóvenes/adultos con ingreso alto y gasto alto
            [1.6, -1.5, -1.5],   # Mayores con ingreso bajo y gasto bajo
            [1.4, 1.5, -1.2],    # Mayores con ingreso alto y gasto bajo/moderado
        ]
    )

    X_blobs, _ = make_blobs(
        n_samples=n_clientes,
        centers=centros_latentes,
        cluster_std=0.48,
        random_state=semilla,
    )

    # Convertimos las 3 dimensiones a rangos realistas de una tienda
    edad = np.round(escalar_a_rango(X_blobs[:, 0], 19, 69)).astype(int)
    ingreso = np.round(escalar_a_rango(X_blobs[:, 1], 650, 5800), -1).astype(int)
    gasto_anual = np.round(escalar_a_rango(X_blobs[:, 2], 450, 9600), -1).astype(int)

    # Observa que aquí NO existe ninguna columna de "Compró" ni respuesta correcta
    df = pd.DataFrame(
        {
            "Cliente_ID": [f"C-{i + 1:03d}" for i in range(n_clientes)],
            "Edad": edad,
            "Ingreso mensual ($)": ingreso,
            "Gasto anual ($)": gasto_anual,
        }
    )
    return df


# ==============================================================================
# FUNCIONES AUXILIARES DE GRÁFICOS Y CÁLCULOS (PESTAÑA 1: SUPERVISADO)
# ==============================================================================
def graficar_frontera_decision(
    modelo,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    eje_x: str,
    eje_y: str,
    titulo: str,
    cliente_nuevo: dict | None = None,
    resolucion: int = 110,
):
    """
    Dibuja un gráfico de dispersión 2D junto con la frontera de decisión del
    modelo entrenado en las 3 variables.

    La tercera variable (la que no está en los ejes X e Y) se mantiene fija en
    su mediana (o en el valor del cliente nuevo si se proporciona) para poder
    visualizar un "corte" 2D fiel al modelo real.
    """
    columnas = list(X_train.columns)
    col_tercera = [c for c in columnas if c not in (eje_x, eje_y)][0]

    # Valor fijo de la tercera variable para construir la malla 2D
    if cliente_nuevo is not None:
        valor_tercera = cliente_nuevo[col_tercera]
    else:
        valor_tercera = float(X_train[col_tercera].median())

    # Combinamos rangos de entrenamiento y prueba con un margen visual
    X_todo = pd.concat([X_train, X_test], axis=0)
    x_min, x_max = X_todo[eje_x].min(), X_todo[eje_x].max()
    y_min, y_max = X_todo[eje_y].min(), X_todo[eje_y].max()
    margen_x = (x_max - x_min) * 0.08
    margen_y = (y_max - y_min) * 0.08

    xx, yy = np.meshgrid(
        np.linspace(x_min - margen_x, x_max + margen_x, resolucion),
        np.linspace(y_min - margen_y, y_max + margen_y, resolucion),
    )

    # Armamos la malla respetando exactamente el orden de columnas del modelo
    malla_dict = {
        eje_x: xx.ravel(),
        eje_y: yy.ravel(),
        col_tercera: np.full(xx.size, valor_tercera),
    }
    malla_df = pd.DataFrame(malla_dict)[columnas]

    # Predicciones de probabilidad para pintar las regiones suavemente
    if hasattr(modelo, "predict_proba"):
        Z_prob = modelo.predict_proba(malla_df)[:, 1].reshape(xx.shape)
    else:
        Z_prob = modelo.predict(malla_df).reshape(xx.shape).astype(float)

    Z_clase = modelo.predict(malla_df).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=110)

    # Fondo coloreado según la clase que predice el modelo en cada zona
    mapa_fondo = ListedColormap(["#fee2e2", "#dcfce7"])
    ax.contourf(xx, yy, Z_clase, alpha=0.55, cmap=mapa_fondo, levels=[-0.5, 0.5, 1.5])

    # Línea exacta donde cambia la decisión del modelo (frontera de decisión)
    ax.contour(
        xx,
        yy,
        Z_prob,
        levels=[0.5],
        colors=["#1e293b"],
        linewidths=2.2,
        linestyles="--",
    )

    # Puntos de entrenamiento (más translúcidos, de referencia)
    ax.scatter(
        X_train.loc[y_train == 0, eje_x],
        X_train.loc[y_train == 0, eje_y],
        c="#dc2626",
        marker="o",
        s=32,
        alpha=0.35,
        label="Entrenamiento: No compró",
    )
    ax.scatter(
        X_train.loc[y_train == 1, eje_x],
        X_train.loc[y_train == 1, eje_y],
        c="#16a34a",
        marker="o",
        s=32,
        alpha=0.35,
        label="Entrenamiento: Sí compró",
    )

    # Puntos de prueba (más visibles) y errores marcados con una X negra
    y_pred_test = modelo.predict(X_test)
    aciertos = y_pred_test == y_test
    errores = ~aciertos

    ax.scatter(
        X_test.loc[(y_test == 0) & aciertos, eje_x],
        X_test.loc[(y_test == 0) & aciertos, eje_y],
        c="#b91c1c",
        edgecolors="white",
        linewidths=0.9,
        marker="s",
        s=62,
        label="Prueba (acierto): No compró",
    )
    ax.scatter(
        X_test.loc[(y_test == 1) & aciertos, eje_x],
        X_test.loc[(y_test == 1) & aciertos, eje_y],
        c="#15803d",
        edgecolors="white",
        linewidths=0.9,
        marker="s",
        s=62,
        label="Prueba (acierto): Sí compró",
    )
    if np.any(errores):
        ax.scatter(
            X_test.loc[errores, eje_x],
            X_test.loc[errores, eje_y],
            c="#facc15",
            edgecolors="#0f172a",
            linewidths=1.4,
            marker="X",
            s=115,
            zorder=6,
            label="Prueba: Error del modelo",
        )

    # Si estamos en el simulador de cliente nuevo, lo dibujamos con una estrella
    if cliente_nuevo is not None:
        ax.scatter(
            [cliente_nuevo[eje_x]],
            [cliente_nuevo[eje_y]],
            c="#2563eb",
            edgecolors="white",
            linewidths=1.8,
            marker="*",
            s=320,
            zorder=8,
            label="Cliente nuevo",
        )

    ax.set_title(titulo, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel(eje_x, fontsize=10)
    ax.set_ylabel(eje_y, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.text(
        0.02,
        0.02,
        f"Corte 2D con '{col_tercera}' = {valor_tercera:.0f}",
        transform=ax.transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#cbd5e1"),
    )
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.9, ncol=1)
    plt.tight_layout()
    return fig


def graficar_matriz_confusion(cm: np.ndarray, titulo: str):
    """
    Dibuja una matriz de confusión 2x2 didáctica con etiquetas claras:
    VN (Verdadero Negativo), FP (Falso Positivo),
    FN (Falso Negativo), VP (Verdadero Positivo).
    """
    fig, ax = plt.subplots(figsize=(4.6, 3.9), dpi=110)
    ax.imshow(cm, cmap="Blues")

    etiquetas_celda = [
        ["Verdadero Negativo\n(Acertó: No compró)", "Falso Positivo\n(Error: predijo Sí)"],
        ["Falso Negativo\n(Error: predijo No)", "Verdadero Positivo\n(Acertó: Sí compró)"],
    ]

    umbral_color = cm.max() / 2.0
    for fila in range(2):
        for col in range(2):
            valor = cm[fila, col]
            color_texto = "white" if valor > umbral_color else "#0f172a"
            ax.text(
                col,
                fila,
                f"{valor}\n{etiquetas_celda[fila][col]}",
                ha="center",
                va="center",
                color=color_texto,
                fontsize=8.8,
                fontweight="bold" if fila == col else "normal",
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predijo: No", "Predijo: Sí"], fontsize=9.5)
    ax.set_yticklabels(["Real: No", "Real: Sí"], fontsize=9.5)
    ax.set_xlabel("Predicción del modelo", fontsize=10, fontweight="bold")
    ax.set_ylabel("Realidad del cliente", fontsize=10, fontweight="bold")
    ax.set_title(titulo, fontsize=11, fontweight="bold", pad=10)
    plt.tight_layout()
    return fig


def ejecutar_entrenamiento_paso_a_paso(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    eje_x: str,
    eje_y: str,
    tipo_modelo: str,
):
    """
    Genera una lista de pasos (snapshots) para animar cómo mejora el modelo en
    cada iteración:
      - Para Regresión Logística: descenso de gradiente paso a paso (SGD con log_loss).
      - Para Árbol de Decisión: crecimiento nivel por nivel (max_depth de 1 a 6).
    """
    pasos = []

    if tipo_modelo == "Regresión Logística (iteraciones de gradiente)":
        escalador = StandardScaler()
        X_train_esc = escalador.fit_transform(X_train)
        X_test_esc = escalador.transform(X_test)

        # Usamos SGDClassifier con pérdida logística (log_loss) y tasa de aprendizaje
        # suave para observar cómo los pesos y la frontera mejoran iteración a iteración.
        sgd = SGDClassifier(
            loss="log_loss",
            learning_rate="constant",
            eta0=0.008,
            random_state=SEMILLA,
        )

        # Entrenamos en 10 iteraciones (épocas), barajando el orden con semilla reproducible
        clases = np.array([0, 1])
        n_iteraciones = 10

        for it in range(1, n_iteraciones + 1):
            rng = np.random.RandomState(SEMILLA + it)
            indices = rng.permutation(len(X_train_esc))
            # En las primeras iteraciones damos pasos con un lote pequeño para que
            # el movimiento inicial de la frontera sea aún más visible didácticamente.
            tam_lote = 24 if it <= 3 else len(X_train_esc)
            lote_idx = indices[:tam_lote]

            sgd.partial_fit(X_train_esc[lote_idx], y_train[lote_idx], classes=clases)

            # Guardamos una copia congelada de los pesos actuales en un Pipeline ligero
            modelo_paso = Pipeline(
                [
                    ("scaler", escalador),
                    (
                        "clf",
                        SGDClassifier(
                            loss="log_loss",
                            learning_rate="constant",
                            eta0=0.008,
                            random_state=SEMILLA,
                        ),
                    ),
                ]
            )
            # Copiamos el estado interno aprendido hasta esta iteración
            modelo_paso.named_steps["clf"].coef_ = sgd.coef_.copy()
            modelo_paso.named_steps["clf"].intercept_ = sgd.intercept_.copy()
            modelo_paso.named_steps["clf"].classes_ = clases.copy()
            modelo_paso.named_steps["clf"].t_ = sgd.t_

            prob_train = modelo_paso.predict_proba(X_train)
            prob_test = modelo_paso.predict_proba(X_test)
            acc_train = accuracy_score(y_train, modelo_paso.predict(X_train))
            acc_test = accuracy_score(y_test, modelo_paso.predict(X_test))
            perdida_train = log_loss(y_train, prob_train, labels=[0, 1])
            perdida_test = log_loss(y_test, prob_test, labels=[0, 1])

            pasos.append(
                {
                    "paso": it,
                    "etiqueta": f"Iteración {it} / {n_iteraciones}",
                    "modelo": modelo_paso,
                    "acc_train": acc_train,
                    "acc_test": acc_test,
                    "perdida_train": perdida_train,
                    "perdida_test": perdida_test,
                }
            )
    else:
        # Árbol de Decisión creciendo de profundidad 1 a 6
        profundidades = [1, 2, 3, 4, 5, 6]
        for prof in profundidades:
            arbol = DecisionTreeClassifier(max_depth=prof, random_state=SEMILLA)
            arbol.fit(X_train, y_train)

            prob_train = arbol.predict_proba(X_train)
            prob_test = arbol.predict_proba(X_test)
            acc_train = accuracy_score(y_train, arbol.predict(X_train))
            acc_test = accuracy_score(y_test, arbol.predict(X_test))
            perdida_train = log_loss(y_train, prob_train, labels=[0, 1])
            perdida_test = log_loss(y_test, prob_test, labels=[0, 1])

            pasos.append(
                {
                    "paso": prof,
                    "etiqueta": f"Profundidad máxima = {prof}",
                    "modelo": arbol,
                    "acc_train": acc_train,
                    "acc_test": acc_test,
                    "perdida_train": perdida_train,
                    "perdida_test": perdida_test,
                }
            )

    return pasos


# ==============================================================================
# FUNCIONES AUXILIARES DE GRÁFICOS Y CÁLCULOS (PESTAÑA 2: NO SUPERVISADO)
# ==============================================================================
@st.cache_data
def calcular_codo_y_silueta(df_no_sup: pd.DataFrame, k_min: int = 1, k_max: int = 8) -> pd.DataFrame:
    """
    Calcula la inercia (para el Método del Codo) y el coeficiente de silueta
    para diferentes valores de K sobre los datos estandarizados.
    """
    columnas = ["Edad", "Ingreso mensual ($)", "Gasto anual ($)"]
    X_esc = StandardScaler().fit_transform(df_no_sup[columnas])

    resultados = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA)
        etiquetas = km.fit_predict(X_esc)
        sil = silhouette_score(X_esc, etiquetas) if k >= 2 else np.nan
        resultados.append({"K": k, "Inercia": km.inertia_, "Silueta": sil})

    return pd.DataFrame(resultados)


def describir_grupos_en_palabras(df_con_grupos: pd.DataFrame) -> list[dict]:
    """
    Traduce los números promedio de cada grupo en descripciones claras y
    cotidianas, por ejemplo: 'jóvenes con ingreso bajo y gasto alto'.
    """
    # Calculamos percentiles 33% y 66% globales para clasificar en bajo/medio/alto
    edad_p33, edad_p66 = np.percentile(df_con_grupos["Edad"], [33, 66])
    ing_p33, ing_p66 = np.percentile(df_con_grupos["Ingreso mensual ($)"], [33, 66])
    gasto_p33, gasto_p66 = np.percentile(df_con_grupos["Gasto anual ($)"], [33, 66])

    descripciones = []
    for grupo_id in sorted(df_con_grupos["Grupo"].unique()):
        sub = df_con_grupos[df_con_grupos["Grupo"] == grupo_id]
        n = len(sub)
        edad_m = sub["Edad"].mean()
        ing_m = sub["Ingreso mensual ($)"].mean()
        gasto_m = sub["Gasto anual ($)"].mean()

        if edad_m < edad_p33:
            txt_edad = "clientes jóvenes"
        elif edad_m <= edad_p66:
            txt_edad = "adultos de edad media"
        else:
            txt_edad = "clientes mayores"

        if ing_m < ing_p33:
            txt_ing = "ingreso bajo"
        elif ing_m <= ing_p66:
            txt_ing = "ingreso medio"
        else:
            txt_ing = "ingreso alto"

        if gasto_m < gasto_p33:
            txt_gasto = "gasto bajo"
        elif gasto_m <= gasto_p66:
            txt_gasto = "gasto moderado"
        else:
            txt_gasto = "gasto alto"

        frase = f"**Grupo {grupo_id + 1}** ({n} clientes): {txt_edad} con {txt_ing} y {txt_gasto}."
        descripciones.append(
            {
                "grupo_id": grupo_id,
                "n": n,
                "edad_m": edad_m,
                "ing_m": ing_m,
                "gasto_m": gasto_m,
                "frase": frase,
            }
        )
    return descripciones


def ejecutar_kmeans_iteraciones(X_esc: np.ndarray, k: int, max_iter: int = 20) -> list[dict]:
    """
    Ejecuta el algoritmo K-Means manualmente iteración por iteración (en el
    espacio estandarizado) para que el usuario pueda ver en vivo cómo:
      1. Se colocan K centroides iniciales al azar.
      2. Cada cliente se asigna al centroide más cercano.
      3. Cada centroide se mueve al promedio de sus clientes.
      4. Se repite hasta que los centroides ya no cambian de lugar.
    """
    rng = np.random.RandomState(SEMILLA)
    # Elegimos K clientes iniciales al azar (sin k-means++) para que el
    # desplazamiento de los centroides sea más notorio y educativo en la animación.
    indices_init = rng.choice(len(X_esc), size=k, replace=False)
    centroides = X_esc[indices_init].copy()

    historial = []

    # Paso 0: centroides recién colocados antes de la primera asignación
    historial.append(
        {
            "iteracion": 0,
            "centroides": centroides.copy(),
            "centroides_prev": None,
            "etiquetas": None,
            "inercia": np.nan,
            "desplazamiento": np.nan,
            "convergio": False,
        }
    )

    for it in range(1, max_iter + 1):
        # Paso A: calcular distancias euclidianas de cada cliente a cada centroide
        distancias = np.linalg.norm(X_esc[:, np.newaxis, :] - centroides[np.newaxis, :, :], axis=2)
        etiquetas = np.argmin(distancias, axis=1)

        # Paso B: recalcular cada centroide como el promedio de sus clientes asignados
        centroides_prev = centroides.copy()
        nuevos_centroides = centroides.copy()
        for c in range(k):
            puntos_c = X_esc[etiquetas == c]
            if len(puntos_c) > 0:
                nuevos_centroides[c] = puntos_c.mean(axis=0)

        # Calculamos cuánto se movieron los centroides y la inercia actual
        desplazamiento = float(np.linalg.norm(nuevos_centroides - centroides_prev))
        dist_final = np.linalg.norm(X_esc - nuevos_centroides[etiquetas], axis=1)
        inercia = float(np.sum(dist_final ** 2))

        convergio = desplazamiento < 1e-4
        centroides = nuevos_centroides

        historial.append(
            {
                "iteracion": it,
                "centroides": centroides.copy(),
                "centroides_prev": centroides_prev.copy(),
                "etiquetas": etiquetas.copy(),
                "inercia": inercia,
                "desplazamiento": desplazamiento,
                "convergio": convergio,
            }
        )

        if convergio:
            break

    return historial


def graficar_clusters(
    df_no_sup: pd.DataFrame,
    etiquetas: np.ndarray | None,
    centroides_orig: np.ndarray,
    eje_x: str,
    eje_y: str,
    titulo: str,
    centroides_prev_orig: np.ndarray | None = None,
):
    """
    Dibuja el gráfico de dispersión de los grupos de K-Means en las unidades
    originales, marcando cada centroide con una estrella grande y, si se proveen
    los centroides anteriores, flechas que muestran cómo se movieron.
    """
    columnas = ["Edad", "Ingreso mensual ($)", "Gasto anual ($)"]
    idx_x = columnas.index(eje_x)
    idx_y = columnas.index(eje_y)

    paleta = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]

    fig, ax = plt.subplots(figsize=(7.0, 4.9), dpi=110)

    if etiquetas is None:
        # Iteración 0: los clientes todavía no tienen grupo asignado
        ax.scatter(
            df_no_sup[eje_x],
            df_no_sup[eje_y],
            c="#94a3b8",
            s=46,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.5,
            label="Clientes (aún sin grupo)",
        )
    else:
        k = len(centroides_orig)
        for g in range(k):
            mascara = etiquetas == g
            ax.scatter(
                df_no_sup.loc[mascara, eje_x],
                df_no_sup.loc[mascara, eje_y],
                c=paleta[g % len(paleta)],
                s=52,
                alpha=0.78,
                edgecolors="white",
                linewidths=0.6,
                label=f"Grupo {g + 1}",
            )

    # Flechas de movimiento desde la posición anterior del centroide
    if centroides_prev_orig is not None:
        for g in range(len(centroides_orig)):
            x0, y0 = centroides_prev_orig[g, idx_x], centroides_prev_orig[g, idx_y]
            x1, y1 = centroides_orig[g, idx_x], centroides_orig[g, idx_y]
            ax.scatter([x0], [y0], c=paleta[g % len(paleta)], marker="o", s=55, alpha=0.4)
            ax.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.8, ls="--"),
                zorder=7,
            )

    # Dibujamos los centroides actuales como estrellas destacadas
    for g in range(len(centroides_orig)):
        cx = centroides_orig[g, idx_x]
        cy = centroides_orig[g, idx_y]
        ax.scatter(
            [cx],
            [cy],
            c=paleta[g % len(paleta)],
            marker="*",
            s=360,
            edgecolors="#0f172a",
            linewidths=1.5,
            zorder=9,
            label="Centroides" if g == 0 else None,
        )
        ax.text(
            cx,
            cy,
            f"  G{g + 1}",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
            zorder=10,
        )

    ax.set_title(titulo, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel(eje_x, fontsize=10)
    ax.set_ylabel(eje_y, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.92)
    plt.tight_layout()
    return fig


# ==============================================================================
# ENCABEZADO PRINCIPAL DE LA APLICACIÓN
# ==============================================================================
st.title("🧠 Laboratorio Visual de Machine Learning")
st.markdown(
    """
    Bienvenido a tu clase interactiva de **Machine Learning**. Aquí vas a ver **por dentro**
    cómo funcionan los dos grandes pilares del aprendizaje automático usando un mismo escenario
    de negocio: **200 clientes de una tienda**.

    Navega por las **5 pestañas** en orden para aprender paso a paso:
    1. **Aprendizaje Supervisado** *(aprendemos con respuestas conocidas)*
    2. **Aprendizaje No Supervisado** *(descubrimos grupos sin respuestas previas)*
    3. **Comparación Final** *(resumen maestro + 3 preguntas de repaso)*
    4. **Aprende del Código** *(cómo está estructurado, cómo pensar un programa de ML, por qué cada gráfica y ejercicios)*
    5. **Cómo se creó este Portal Web** *(cómo funciona Streamlit y cómo construir tu propia app desde cero)*
    """
)

# Generamos los dos datasets sintéticos reproducibles una sola vez
df_sup = generar_datos_supervisados()
df_no_sup = generar_datos_no_supervisados()

# Creamos las 5 pestañas principales
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🎯 1. Aprendizaje Supervisado",
        "🧩 2. Aprendizaje No Supervisado",
        "⚖️ 3. Comparación Final",
        "💻 4. Aprende del Código",
        "🌐 5. Cómo se creó este Portal Web",
    ]
)


# ==============================================================================
# PESTAÑA 1: APRENDIZAJE SUPERVISADO
# ==============================================================================
with tab1:
    st.header("🎯 Aprendizaje Supervisado: Clasificación de Clientes")

    st.markdown(
        """
        <div class="caja-profe">
        <b>👨‍🏫 ¿Qué hace el aprendizaje supervisado?</b><br>
        Imagina que tienes un profesor que te entrega ejercicios <b>junto con la respuesta correcta</b>.
        El programa estudia muchos ejemplos históricos para descubrir reglas matemáticas que conectan
        los datos de entrada con la respuesta esperada, y así poder <b>predecir clientes nuevos</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # PASO 1: TABLA DE DATOS Y EXPLICACIÓN DE LA ETIQUETA
    # --------------------------------------------------------------------------
    st.subheader("1️⃣ Los datos de entrada y qué es la etiqueta")

    col_tabla, col_exp = st.columns([1.45, 1])
    with col_tabla:
        vista_sup = st.radio(
            "¿Qué registros deseas ver en la tabla?",
            ["Primeros 15", "Últimos 15", "Todos (200)"],
            horizontal=True,
            key="vista_tabla_sup",
        )
        df_sup_visible = df_sup[["Cliente_ID", "Edad", "Ingreso mensual ($)", "Visitas al mes", "Compró"]]
        if vista_sup == "Primeros 15":
            df_sup_mostrar = df_sup_visible.head(15)
            nota_sup = "Mostrando los primeros 15 de los 200 clientes generados con `make_classification`."
        elif vista_sup == "Últimos 15":
            df_sup_mostrar = df_sup_visible.tail(15)
            nota_sup = "Mostrando los últimos 15 de los 200 clientes (C-186 a C-200)."
        else:
            df_sup_mostrar = df_sup_visible
            nota_sup = "Mostrando todos los 200 clientes dentro de esta misma caja (desliza verticalmente para recorrerlos)."

        st.dataframe(
            df_sup_mostrar,
            use_container_width=True,
            hide_index=True,
            height=380,
        )
        st.caption(nota_sup)

    with col_exp:
        total_si = int((df_sup["Compró_num"] == 1).sum())
        total_no = int((df_sup["Compró_num"] == 0).sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Total clientes", len(df_sup))
        m2.metric("Compró = Sí", total_si)
        m3.metric("Compró = No", total_no)

        st.info(
            """
            **¿Qué es cada columna?**
            - **Características (`X`):** `Edad`, `Ingreso mensual ($)` y `Visitas al mes`. Son las pistas que describen a cada cliente.
            - **Etiqueta (`y`):** la columna **`Compró` (`Sí` / `No`)**. Es la **respuesta correcta** que ya conocemos del pasado y que el modelo debe aprender a predecir.
            
            Como queremos predecir una categoría (`Sí` o `No`), esto es un problema de **Clasificación**.
            """
        )

    st.divider()

    # --------------------------------------------------------------------------
    # PASO 2: DIVISIÓN ENTRENAMIENTO (80%) Y PRUEBA (20%)
    # --------------------------------------------------------------------------
    st.subheader("2️⃣ División en Entrenamiento (80%) y Prueba (20%)")

    columnas_x = ["Edad", "Ingreso mensual ($)", "Visitas al mes"]
    X = df_sup[columnas_x]
    y = df_sup["Compró_num"].values

    # Dividimos estratificando por 'y' para conservar la proporción de Sí/No en ambos grupos
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        df_sup.index.values,
        test_size=0.20,
        random_state=SEMILLA,
        stratify=y,
    )

    st.markdown(
        """
        <div class="caja-profe">
        <b>📝 ¿Por qué dividimos los datos en dos partes?</b><br>
        Es exactamente igual que estudiar para un examen: si el examen tuviera exactamente las mismas
        preguntas que memorizaste, sacarías 10 sin haber entendido realmente.<br>
        • <b>Entrenamiento (80% = 160 clientes):</b> los datos con los que el modelo <i>estudia</i>.<br>
        • <b>Prueba (20% = 40 clientes):</b> clientes que el modelo <b>nunca vio</b> durante el entrenamiento; sirven para evaluarlo con honestidad.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_div1, col_div2 = st.columns([1, 1.35])

    with col_div1:
        # Gráfico de barras apiladas mostrando cantidad y balance de clases
        fig_div, ax_div = plt.subplots(figsize=(5.2, 3.8), dpi=110)
        grupos_div = ["Entrenamiento\n(80%)", "Prueba\n(20%)"]
        conteo_no = [int((y_train == 0).sum()), int((y_test == 0).sum())]
        conteo_si = [int((y_train == 1).sum()), int((y_test == 1).sum())]

        ax_div.bar(grupos_div, conteo_no, color="#ef4444", alpha=0.85, label="No compró")
        ax_div.bar(grupos_div, conteo_si, bottom=conteo_no, color="#22c55e", alpha=0.85, label="Sí compró")

        for i in range(2):
            ax_div.text(i, conteo_no[i] / 2, f"No: {conteo_no[i]}", ha="center", va="center", color="white", fontweight="bold")
            ax_div.text(i, conteo_no[i] + conteo_si[i] / 2, f"Sí: {conteo_si[i]}", ha="center", va="center", color="white", fontweight="bold")
            ax_div.text(i, conteo_no[i] + conteo_si[i] + 5, f"Total: {conteo_no[i] + conteo_si[i]}", ha="center", fontweight="bold")

        ax_div.set_ylim(0, 195)
        ax_div.set_ylabel("Número de clientes")
        ax_div.set_title("Reparto 80% Entrenamiento vs 20% Prueba", fontweight="bold")
        ax_div.legend(loc="upper right")
        ax_div.grid(axis="y", linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_div, use_container_width=True)
        plt.close(fig_div)

    with col_div2:
        # Gráfico de dispersión mostrando cuáles puntos se guardan para entrenar y cuáles para probar
        fig_split, ax_split = plt.subplots(figsize=(6.4, 3.8), dpi=110)
        ax_split.scatter(
            X_train["Ingreso mensual ($)"],
            X_train["Visitas al mes"],
            c="#3b82f6",
            alpha=0.65,
            s=45,
            label="Entrenamiento (160 clientes)",
        )
        ax_split.scatter(
            X_test["Ingreso mensual ($)"],
            X_test["Visitas al mes"],
            c="#f97316",
            edgecolors="#0f172a",
            linewidths=0.8,
            marker="D",
            s=58,
            label="Prueba / Examen (40 clientes)",
        )
        ax_split.set_title("Cómo se reparten los clientes en el mapa", fontweight="bold")
        ax_split.set_xlabel("Ingreso mensual ($)")
        ax_split.set_ylabel("Visitas al mes")
        ax_split.legend(loc="best")
        ax_split.grid(True, linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_split, use_container_width=True)
        plt.close(fig_split)

    st.divider()

    # --------------------------------------------------------------------------
    # PASO 3 Y 4: ENTRENAR DOS MODELOS Y VER SUS FRONTERAS DE DECISIÓN
    # --------------------------------------------------------------------------
    st.subheader("3️⃣ y 4️⃣ Comparación de modelos y Frontera de Decisión")

    # Entrenamos Regresión Logística (con escalado estándar dentro de un Pipeline)
    modelo_log = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=SEMILLA)),
        ]
    )
    modelo_log.fit(X_train, y_train)

    # Entrenamos Árbol de Decisión (profundidad 4 para que aprenda bien sin memorizar ruido)
    modelo_arbol = DecisionTreeClassifier(max_depth=4, random_state=SEMILLA)
    modelo_arbol.fit(X_train, y_train)

    st.markdown(
        """
        Vamos a entrenar **dos modelos distintos** con los mismos 160 clientes de entrenamiento:
        - **Regresión Logística:** traza una **frontera recta** (lineal) que separa a quienes compran de quienes no.
        - **Árbol de Decisión:** hace preguntas secuenciales tipo *"¿Visitas > 11? ¿Ingreso > $2,800?"*, creando una **frontera escalonada (en rectángulos)**.
        """
    )

    # Selector de ejes para explorar las 3 variables en 2D
    pares_ejes_sup = {
        "Ingreso mensual ($) vs Visitas al mes": ("Ingreso mensual ($)", "Visitas al mes"),
        "Edad vs Ingreso mensual ($)": ("Edad", "Ingreso mensual ($)"),
        "Edad vs Visitas al mes": ("Edad", "Visitas al mes"),
    }
    seleccion_ejes_sup = st.selectbox(
        "Elige qué dos variables quieres ver en los ejes del gráfico:",
        options=list(pares_ejes_sup.keys()),
        index=0,
        key="ejes_sup",
    )
    eje_x_sup, eje_y_sup = pares_ejes_sup[seleccion_ejes_sup]

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        fig_log = graficar_frontera_decision(
            modelo_log,
            X_train,
            y_train,
            X_test,
            y_test,
            eje_x_sup,
            eje_y_sup,
            "Regresión Logística (Frontera Lineal)",
        )
        st.pyplot(fig_log, use_container_width=True)
        plt.close(fig_log)

    with col_f2:
        fig_arb = graficar_frontera_decision(
            modelo_arbol,
            X_train,
            y_train,
            X_test,
            y_test,
            eje_x_sup,
            eje_y_sup,
            "Árbol de Decisión (Frontera Escalonada)",
        )
        st.pyplot(fig_arb, use_container_width=True)
        plt.close(fig_arb)

    st.caption(
        "💡 Interpretación: La zona verde es donde el modelo predice 'Sí comprará' y la zona roja donde predice 'No comprará'. "
        "La línea punteada es la frontera de decisión. Los cuadrados son los clientes de prueba y las **X amarillas** son los errores."
    )

    st.divider()

    # --------------------------------------------------------------------------
    # PASO 5: BOTÓN "ENTRENAR PASO A PASO"
    # --------------------------------------------------------------------------
    st.subheader("5️⃣ Ver cómo aprende el modelo: Entrenamiento paso a paso")

    st.markdown(
        """
        ¿Qué ocurre **por dentro** mientras un modelo entrena? No aprende de golpe: va ajustando sus
        parámetros en rondas sucesivas (iteraciones) para reducir su error. Pulsa el botón para verlo en vivo.
        """
    )

    col_ctrl1, col_ctrl2 = st.columns([1.4, 1])
    with col_ctrl1:
        modelo_animar = st.selectbox(
            "¿Qué proceso de aprendizaje quieres animar?",
            [
                "Regresión Logística (iteraciones de gradiente)",
                "Árbol de Decisión (crecimiento por profundidad)",
            ],
            key="anim_sup_modelo",
        )
    with col_ctrl2:
        st.write("")  # Espaciado vertical para alinear el botón
        st.write("")
        btn_paso_a_paso = st.button("▶️ Entrenar paso a paso", type="primary", use_container_width=True)

    # Contenedor reservado donde se actualizará la animación en tiempo real
    zona_anim_sup = st.empty()

    if btn_paso_a_paso:
        pasos = ejecutar_entrenamiento_paso_a_paso(
            X_train, y_train, X_test, y_test, eje_x_sup, eje_y_sup, modelo_animar
        )

        hist_x = []
        hist_acc_train = []
        hist_acc_test = []
        hist_loss_train = []

        for info in pasos:
            hist_x.append(info["paso"])
            hist_acc_train.append(info["acc_train"] * 100)
            hist_acc_test.append(info["acc_test"] * 100)
            hist_loss_train.append(info["perdida_train"])

            with zona_anim_sup.container():
                st.markdown(f"**🔄 Estado actual:** `{info['etiqueta']}`")
                k1, k2, k3 = st.columns(3)
                k1.metric("Exactitud en Entrenamiento", f"{info['acc_train'] * 100:.1f}%")
                k2.metric("Exactitud en Prueba", f"{info['acc_test'] * 100:.1f}%")
                k3.metric("Error (Log-Loss)", f"{info['perdida_train']:.3f}")

                c_izq, c_der = st.columns([1.15, 1])
                with c_izq:
                    fig_paso = graficar_frontera_decision(
                        info["modelo"],
                        X_train,
                        y_train,
                        X_test,
                        y_test,
                        eje_x_sup,
                        eje_y_sup,
                        f"Frontera en {info['etiqueta']}",
                        resolucion=75,
                    )
                    st.pyplot(fig_paso, use_container_width=True)
                    plt.close(fig_paso)

                with c_der:
                    fig_curva, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.4, 4.8), dpi=110, sharex=True)
                    ax1.plot(hist_x, hist_acc_train, marker="o", color="#2563eb", lw=2, label="Entrenamiento")
                    ax1.plot(hist_x, hist_acc_test, marker="s", color="#16a34a", lw=2, label="Prueba")
                    ax1.set_ylim(40, 105)
                    ax1.set_ylabel("Exactitud (%)")
                    ax1.set_title("Mejora de la Exactitud por paso", fontsize=10, fontweight="bold")
                    ax1.grid(True, linestyle=":", alpha=0.5)
                    ax1.legend(loc="lower right", fontsize=8.5)

                    ax2.plot(hist_x, hist_loss_train, marker="o", color="#dc2626", lw=2, label="Error (Log-Loss)")
                    ax2.set_ylabel("Error")
                    ax2.set_xlabel("Iteración / Profundidad")
                    ax2.set_title("Reducción del Error en cada paso", fontsize=10, fontweight="bold")
                    ax2.grid(True, linestyle=":", alpha=0.5)
                    ax2.legend(loc="upper right", fontsize=8.5)

                    plt.tight_layout()
                    st.pyplot(fig_curva, use_container_width=True)
                    plt.close(fig_curva)

            time.sleep(0.30)

        st.success(
            "✅ ¡Entrenamiento completado! Observa cómo al principio el modelo comete más errores y, "
            "a medida que avanza cada iteración, la frontera se acomoda mejor, el error baja y la exactitud sube."
        )
    else:
        zona_anim_sup.info(
            "👆 Haz clic en **'▶️ Entrenar paso a paso'** para ver en vivo cómo se mueve la frontera de decisión "
            "y cómo mejora la exactitud del modelo en cada iteración."
        )

    st.divider()

    # --------------------------------------------------------------------------
    # PASO 6: EVALUACIÓN (MATRIZ DE CONFUSIÓN, ACCURACY, PRECISIÓN, RECALL)
    # --------------------------------------------------------------------------
    st.subheader("6️⃣ Evaluación: Matriz de confusión, métricas y dónde se equivoca")

    y_pred_log = modelo_log.predict(X_test)
    y_pred_arb = modelo_arbol.predict(X_test)

    acc_log = accuracy_score(y_test, y_pred_log)
    prec_log = precision_score(y_test, y_pred_log, zero_division=0)
    rec_log = recall_score(y_test, y_pred_log, zero_division=0)
    cm_log = confusion_matrix(y_test, y_pred_log)

    acc_arb = accuracy_score(y_test, y_pred_arb)
    prec_arb = precision_score(y_test, y_pred_arb, zero_division=0)
    rec_arb = recall_score(y_test, y_pred_arb, zero_division=0)
    cm_arb = confusion_matrix(y_test, y_pred_arb)

    col_eval1, col_eval2 = st.columns(2)

    with col_eval1:
        st.markdown("#### 📈 Regresión Logística (en los 40 clientes de prueba)")
        e1, e2, e3 = st.columns(3)
        e1.metric("Exactitud (Accuracy)", f"{acc_log * 100:.1f}%")
        e2.metric("Precisión", f"{prec_log * 100:.1f}%")
        e3.metric("Recall (Sensibilidad)", f"{rec_log * 100:.1f}%")

        fig_cm1 = graficar_matriz_confusion(cm_log, "Matriz de Confusión — Regresión Logística")
        st.pyplot(fig_cm1, use_container_width=True)
        plt.close(fig_cm1)

    with col_eval2:
        st.markdown("#### 🌳 Árbol de Decisión (en los 40 clientes de prueba)")
        e4, e5, e6 = st.columns(3)
        e4.metric("Exactitud (Accuracy)", f"{acc_arb * 100:.1f}%")
        e5.metric("Precisión", f"{prec_arb * 100:.1f}%")
        e6.metric("Recall (Sensibilidad)", f"{rec_arb * 100:.1f}%")

        fig_cm2 = graficar_matriz_confusion(cm_arb, "Matriz de Confusión — Árbol de Decisión")
        st.pyplot(fig_cm2, use_container_width=True)
        plt.close(fig_cm2)

    st.markdown(
        """
        <div class="caja-profe">
        <b>📖 ¿Qué significa cada métrica en palabras simples?</b>
        <ul>
          <li><b>Exactitud (Accuracy):</b> De cada 100 clientes del examen, ¿a cuántos les acertó el modelo en total (tanto "Sí" como "No")?</li>
          <li><b>Precisión (Precision):</b> Cuando el modelo afirma <i>"este cliente SÍ va a comprar"</i>, ¿qué porcentaje de veces tenía razón?
              Es clave si enviar una promoción o descuento cuesta dinero (quieres evitar <b>Falsos Positivos</b>).</li>
          <li><b>Recall (Sensibilidad):</b> De todos los clientes que <i>realmente sí iban a comprar</i>, ¿a qué porcentaje logró detectar el modelo?
              Es clave si no quieres dejar escapar compradores potenciales (quieres evitar <b>Falsos Negativos</b>).</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Inspección concreta de dónde se equivoca cada modelo
    st.markdown("#### 🔎 ¿Dónde se equivoca exactamente el modelo?")
    modelo_insp = st.radio(
        "Elige qué modelo inspeccionar para ver sus errores en el conjunto de prueba:",
        ["Regresión Logística", "Árbol de Decisión"],
        horizontal=True,
    )
    preds_insp = y_pred_log if modelo_insp == "Regresión Logística" else y_pred_arb
    probs_insp = (
        modelo_log.predict_proba(X_test)[:, 1]
        if modelo_insp == "Regresión Logística"
        else modelo_arbol.predict_proba(X_test)[:, 1]
    )

    df_test_resultados = df_sup.loc[idx_test, ["Cliente_ID", "Edad", "Ingreso mensual ($)", "Visitas al mes", "Compró"]].copy()
    df_test_resultados["Predicción"] = np.where(preds_insp == 1, "Sí", "No")
    df_test_resultados["Prob. de comprar"] = [f"{p * 100:.1f}%" for p in probs_insp]
    df_test_resultados["Tipo de error"] = np.where(
        (y_test == 0) & (preds_insp == 1),
        "Falso Positivo (dijo Sí, pero era No)",
        np.where(
            (y_test == 1) & (preds_insp == 0),
            "Falso Negativo (dijo No, pero era Sí)",
            "Acierto",
        ),
    )

    df_errores = df_test_resultados[df_test_resultados["Tipo de error"] != "Acierto"]
    n_fp = int(((y_test == 0) & (preds_insp == 1)).sum())
    n_fn = int(((y_test == 1) & (preds_insp == 0)).sum())

    if len(df_errores) == 0:
        st.success(f"¡{modelo_insp} acertó el 100% de los clientes de prueba sin errores!")
    else:
        st.markdown(
            f"""
            <div class="caja-alerta">
            <b>Diagnóstico de errores para {modelo_insp}:</b> Cometió <b>{len(df_errores)} errores</b> de 40 clientes de prueba:
            <b>{n_fp} Falso(s) Positivo(s)</b> y <b>{n_fn} Falso(s) Negativo(s)</b>.<br>
            Casi siempre estos errores ocurren en clientes "intermedios" situados muy cerca de la frontera de decisión,
            o casos atípicos (por ejemplo, alguien con muchas visitas que al final no compró).
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(df_errores, use_container_width=True, hide_index=True)

    st.divider()

    # --------------------------------------------------------------------------
    # PASO 7: SIMULADOR DE CLIENTE NUEVO CON SLIDERS
    # --------------------------------------------------------------------------
    st.subheader("7️⃣ Prueba el modelo con un cliente nuevo")

    st.markdown(
        "Mueve los controles para inventar un cliente que la tienda nunca ha visto antes y observa "
        "cómo predicen ambos modelos si comprará o no, junto con su **probabilidad**."
    )

    col_sl, col_pred = st.columns([1, 1.3])

    with col_sl:
        edad_nueva = st.slider("Edad del cliente (años)", min_value=18, max_value=70, value=35, step=1)
        ingreso_nuevo = st.slider("Ingreso mensual ($)", min_value=700, max_value=5600, value=3200, step=50)
        visitas_nuevas = st.slider("Visitas al mes", min_value=1, max_value=24, value=14, step=1)

        modelo_sim = st.radio(
            "Modelo a mostrar en el mapa:",
            ["Regresión Logística", "Árbol de Decisión"],
            key="modelo_sim_nuevo",
        )

        # Armamos el DataFrame con 1 fila para consultar a los modelos
        cliente_df = pd.DataFrame(
            [
                {
                    "Edad": edad_nueva,
                    "Ingreso mensual ($)": ingreso_nuevo,
                    "Visitas al mes": visitas_nuevas,
                }
            ]
        )

        pred_log_nuevo = int(modelo_log.predict(cliente_df)[0])
        prob_log_nuevo = float(modelo_log.predict_proba(cliente_df)[0, 1])

        pred_arb_nuevo = int(modelo_arbol.predict(cliente_df)[0])
        prob_arb_nuevo = float(modelo_arbol.predict_proba(cliente_df)[0, 1])

        st.markdown("#### 🔮 Predicción en vivo")
        r1, r2 = st.columns(2)
        with r1:
            texto_log = "✅ SÍ comprará" if pred_log_nuevo == 1 else "❌ NO comprará"
            st.metric("Regresión Logística", texto_log, f"Prob. Sí: {prob_log_nuevo * 100:.1f}%")
            st.progress(min(max(prob_log_nuevo, 0.0), 1.0))
        with r2:
            texto_arb = "✅ SÍ comprará" if pred_arb_nuevo == 1 else "❌ NO comprará"
            st.metric("Árbol de Decisión", texto_arb, f"Prob. Sí: {prob_arb_nuevo * 100:.1f}%")
            st.progress(min(max(prob_arb_nuevo, 0.0), 1.0))

    with col_pred:
        modelo_activo = modelo_log if modelo_sim == "Regresión Logística" else modelo_arbol
        cliente_dict = {
            "Edad": edad_nueva,
            "Ingreso mensual ($)": ingreso_nuevo,
            "Visitas al mes": visitas_nuevas,
        }
        fig_nuevo = graficar_frontera_decision(
            modelo_activo,
            X_train,
            y_train,
            X_test,
            y_test,
            eje_x_sup,
            eje_y_sup,
            f"Ubicación del cliente nuevo ({modelo_sim})",
            cliente_nuevo=cliente_dict,
        )
        st.pyplot(fig_nuevo, use_container_width=True)
        plt.close(fig_nuevo)


# ==============================================================================
# PESTAÑA 2: APRENDIZAJE NO SUPERVISADO
# ==============================================================================
with tab2:
    st.header("🧩 Aprendizaje No Supervisado: Segmentación de Clientes (K-Means)")

    st.markdown(
        """
        <div class="caja-profe">
        <b>👨‍🏫 ¿Qué hace el aprendizaje no supervisado?</b><br>
        Ahora <b>quitamos al profesor y quitamos las respuestas correctas</b>. El programa recibe solo las
        características de los clientes y debe descubrir por sí mismo qué clientes se parecen entre sí
        para formar <b>grupos naturales (clústeres)</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # PASO 1: TABLA SIN ETIQUETA
    # --------------------------------------------------------------------------
    st.subheader("1️⃣ Los datos SIN etiqueta: el programa trabaja a ciegas")

    col_t2, col_e2 = st.columns([1.4, 1])
    with col_t2:
        vista_ns = st.radio(
            "¿Qué registros deseas ver en la tabla?",
            ["Primeros 15", "Últimos 15", "Todos (200)"],
            horizontal=True,
            key="vista_tabla_ns",
        )
        if vista_ns == "Primeros 15":
            df_ns_mostrar = df_no_sup.head(15)
            nota_ns = "Mostrando los primeros 15 de los 200 clientes generados con `make_blobs`. Nota que NO existe la columna 'Compró'."
        elif vista_ns == "Últimos 15":
            df_ns_mostrar = df_no_sup.tail(15)
            nota_ns = "Mostrando los últimos 15 de los 200 clientes (C-186 a C-200), sin columna de etiqueta."
        else:
            df_ns_mostrar = df_no_sup
            nota_ns = "Mostrando todos los 200 clientes dentro de esta misma caja desplazable, sin etiqueta."

        st.dataframe(df_ns_mostrar, use_container_width=True, hide_index=True, height=380)
        st.caption(nota_ns)

    with col_e2:
        st.markdown(
            """
            <div class="caja-alerta">
            <b>⚠️ ¡Fíjate en la gran diferencia!</b><br>
            Aquí <b>NO hay columna <code>Compró</code></b> ni ninguna etiqueta que diga a qué grupo pertenece cada cliente.<br><br>
            El algoritmo solo ve tres números por persona:
            <ul>
              <li><code>Edad</code></li>
              <li><code>Ingreso mensual ($)</code></li>
              <li><code>Gasto anual ($)</code></li>
            </ul>
            Su misión es medir qué clientes están "cerca" unos de otros y agruparlos automáticamente.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # --------------------------------------------------------------------------
    # PASO 2 Y 3: K-MEANS, SLIDER DE K (2 A 6) Y ANIMACIÓN ITERACIÓN A ITERACIÓN
    # --------------------------------------------------------------------------
    st.subheader("2️⃣ y 3️⃣ Algoritmo K-Means: elegir K y ver cómo se mueven los centroides")

    columnas_ns = ["Edad", "Ingreso mensual ($)", "Gasto anual ($)"]
    # Estandarizamos internamente para que el gasto (miles de $) no opaque a la edad (decenas de años)
    escalador_ns = StandardScaler()
    X_ns_esc = escalador_ns.fit_transform(df_no_sup[columnas_ns])

    col_k1, col_k2, col_k3 = st.columns([1.1, 1.2, 1])
    with col_k1:
        k_elegido = st.slider(
            "Elige el número de grupos (K):",
            min_value=2,
            max_value=6,
            value=4,
            step=1,
            help="K indica cuántos grupos distintos le pides a K-Means que encuentre.",
        )
    with col_k2:
        pares_ejes_ns = {
            "Ingreso mensual ($) vs Gasto anual ($)": ("Ingreso mensual ($)", "Gasto anual ($)"),
            "Edad vs Gasto anual ($)": ("Edad", "Gasto anual ($)"),
            "Edad vs Ingreso mensual ($)": ("Edad", "Ingreso mensual ($)"),
        }
        sel_ejes_ns = st.selectbox(
            "Elige los dos ejes del gráfico:",
            options=list(pares_ejes_ns.keys()),
            index=0,
            key="ejes_ns",
        )
        eje_x_ns, eje_y_ns = pares_ejes_ns[sel_ejes_ns]
    with col_k3:
        st.write("")
        st.write("")
        btn_animar_kmeans = st.button("▶️ Ver iteración por iteración", type="primary", use_container_width=True)

    # Ajustamos K-Means final de scikit-learn para el K elegido
    kmeans_final = KMeans(n_clusters=k_elegido, n_init=10, random_state=SEMILLA)
    etiquetas_finales = kmeans_final.fit_predict(X_ns_esc)
    centroides_finales_orig = escalador_ns.inverse_transform(kmeans_final.cluster_centers_)

    # Zona principal del gráfico (se usa tanto para el resultado final como para la animación)
    zona_kmeans = st.empty()

    if btn_animar_kmeans:
        historial_km = ejecutar_kmeans_iteraciones(X_ns_esc, k=k_elegido, max_iter=20)
        for paso in historial_km:
            cent_orig = escalador_ns.inverse_transform(paso["centroides"])
            cent_prev_orig = (
                escalador_ns.inverse_transform(paso["centroides_prev"])
                if paso["centroides_prev"] is not None
                else None
            )

            with zona_kmeans.container():
                if paso["iteracion"] == 0:
                    st.info(
                        f"**Paso 0 (Inicialización):** K-Means coloca {k_elegido} centroides iniciales (estrellas) "
                        "al azar sobre el mapa antes de asignar a los clientes."
                    )
                else:
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Iteración actual", f"#{paso['iteracion']}")
                    c2.metric("Movimiento de centroides", f"{paso['desplazamiento']:.4f}")
                    c3.metric("Inercia actual", f"{paso['inercia']:.1f}")

                fig_it = graficar_clusters(
                    df_no_sup,
                    paso["etiquetas"],
                    cent_orig,
                    eje_x_ns,
                    eje_y_ns,
                    f"K-Means paso a paso — Iteración {paso['iteracion']} (K = {k_elegido})",
                    centroides_prev_orig=cent_prev_orig,
                )
                st.pyplot(fig_it, use_container_width=True)
                plt.close(fig_it)

            time.sleep(0.50)

        st.success(
            f"✅ **¡Los grupos se estabilizaron en la iteración {historial_km[-1]['iteracion']}!** "
            "Los centroides ya casi no se movieron, así que el algoritmo se detiene porque encontró grupos estables."
        )
    else:
        with zona_kmeans.container():
            fig_km = graficar_clusters(
                df_no_sup,
                etiquetas_finales,
                centroides_finales_orig,
                eje_x_ns,
                eje_y_ns,
                f"Clientes agrupados con K-Means (K = {k_elegido})",
            )
            st.pyplot(fig_km, use_container_width=True)
            plt.close(fig_km)
            st.caption(
                "💡 Las estrellas grandes marcan el **centroide** (el punto promedio) de cada grupo. "
                "Internamente estandarizamos las 3 variables para que ninguna domine por tener números más grandes."
            )

    st.divider()

    # --------------------------------------------------------------------------
    # PASO 4: MÉTODO DEL CODO (ELBOW METHOD)
    # --------------------------------------------------------------------------
    st.subheader("4️⃣ ¿Cómo sabemos cuántos grupos elegir? El Método del Codo (Elbow Method)")

    df_codo = calcular_codo_y_silueta(df_no_sup, k_min=1, k_max=8)

    col_codo_graf, col_codo_txt = st.columns([1.35, 1])

    with col_codo_graf:
        fig_codo, ax_codo = plt.subplots(figsize=(6.4, 4.1), dpi=110)
        ax_codo.plot(df_codo["K"], df_codo["Inercia"], marker="o", color="#2563eb", lw=2.4, markersize=7)

        # Marcamos el punto elegido por el usuario con el slider
        inercia_k = float(df_codo.loc[df_codo["K"] == k_elegido, "Inercia"].values[0])
        ax_codo.scatter(
            [k_elegido],
            [inercia_k],
            color="#dc2626",
            s=140,
            zorder=6,
            label=f"Tu K elegido (K = {k_elegido})",
        )

        # Anotamos visualmente la zona del codo en K = 4
        inercia_4 = float(df_codo.loc[df_codo["K"] == 4, "Inercia"].values[0])
        ax_codo.annotate(
            "¡Aquí está el 'codo'!\n(K = 4)",
            xy=(4, inercia_4),
            xytext=(5.0, inercia_4 + 140),
            arrowprops=dict(arrowstyle="->", color="#059669", lw=2),
            fontsize=9.5,
            fontweight="bold",
            color="#059669",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#ecfdf5", edgecolor="#059669"),
        )

        ax_codo.set_xticks(df_codo["K"])
        ax_codo.set_xlabel("Número de grupos (K)")
        ax_codo.set_ylabel("Inercia (menor = grupos más compactos)")
        ax_codo.set_title("Método del Codo: Inercia según el valor de K", fontweight="bold")
        ax_codo.grid(True, linestyle=":", alpha=0.55)
        ax_codo.legend(loc="upper right")
        plt.tight_layout()
        st.pyplot(fig_codo, use_container_width=True)
        plt.close(fig_codo)

    with col_codo_txt:
        st.markdown(
            """
            <div class="caja-profe">
            <b>💪 ¿Cómo se lee el Método del Codo?</b><br><br>
            Cada vez que agregas más grupos (<code>K</code>), la <b>inercia</b> siempre baja porque los puntos
            quedan más cerca de su centroide.<br><br>
            Pero llega un punto donde la curva se dobla como un <b>brazo formando un codo</b>:
            <ul>
              <li>De <b>K=1 a K=4</b> la inercia cae bruscamente (cada grupo nuevo realmente explica un perfil distinto).</li>
              <li>De <b>K=4 en adelante</b> la mejora es muy pequeña (ya solo estás partiendo grupos buenos en pedazos innecesarios).</li>
            </ul>
            Por eso el punto del "codo" (<b>K = 4</b>) suele ser el equilibrio ideal.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # --------------------------------------------------------------------------
    # PASO 5: DESCRIPCIÓN DE CADA GRUPO EN PALABRAS SIMPLES
    # --------------------------------------------------------------------------
    st.subheader(f"5️⃣ Interpretación de los {k_elegido} grupos descubiertos (en palabras simples)")

    df_con_grupos = df_no_sup.copy()
    df_con_grupos["Grupo"] = etiquetas_finales
    descripciones = describir_grupos_en_palabras(df_con_grupos)

    col_desc_izq, col_desc_der = st.columns([1.15, 1])

    with col_desc_izq:
        for d in descripciones:
            st.markdown(
                f"""
                <div class="tarjeta-grupo">
                {d['frase']}<br>
                <small>Promedios → Edad: <b>{d['edad_m']:.1f} años</b> |
                Ingreso: <b>${d['ing_m']:,.0f}/mes</b> |
                Gasto anual: <b>${d['gasto_m']:,.0f}</b></small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_desc_der:
        resumen_grupos = pd.DataFrame(
            [
                {
                    "Grupo": f"Grupo {d['grupo_id'] + 1}",
                    "Clientes": d["n"],
                    "Edad prom.": round(d["edad_m"], 1),
                    "Ingreso prom. ($)": int(round(d["ing_m"])),
                    "Gasto anual prom. ($)": int(round(d["gasto_m"])),
                }
                for d in descripciones
            ]
        )
        st.markdown("**Resumen numérico por grupo:**")
        st.dataframe(resumen_grupos, use_container_width=True, hide_index=True)
        st.caption(
            "Así es como un equipo de marketing convierte los números de K-Means en estrategias "
            "(por ejemplo, ofertas especiales para jóvenes de gasto alto o programas de fidelización para clientes mayores)."
        )

    st.divider()

    # --------------------------------------------------------------------------
    # PASO 6: MÉTRICAS DE INERCIA Y COEFICIENTE DE SILUETA
    # --------------------------------------------------------------------------
    st.subheader("6️⃣ ¿Qué tan buenos quedaron los grupos? Inercia y Coeficiente de Silueta")

    inercia_actual = float(kmeans_final.inertia_)
    silueta_actual = float(silhouette_score(X_ns_esc, etiquetas_finales))

    m_ns1, m_ns2 = st.columns(2)
    m_ns1.metric(
        label=f"Inercia (para K = {k_elegido})",
        value=f"{inercia_actual:.1f}",
        help="Suma de distancias al cuadrado de cada cliente a su centroide (en datos estandarizados). Menor = grupos más apretados.",
    )
    m_ns2.metric(
        label=f"Coeficiente de Silueta (para K = {k_elegido})",
        value=f"{silueta_actual:.3f}",
        help="Va de -1 a +1. Más cerca de +1 significa grupos muy bien separados y compactos.",
    )

    # Calificación pedagógica inmediata según el valor de silueta
    if silueta_actual >= 0.55:
        calidad_txt = "🟢 **Excelente separación:** los grupos están bien definidos y casi no se mezclan entre sí."
    elif silueta_actual >= 0.35:
        calidad_txt = "🟡 **Separación aceptable:** hay estructura de grupos, aunque algunos perfiles están algo mezclados."
    else:
        calidad_txt = "🟠 **Separación débil:** varios grupos se solapan; prueba ajustar K mirando el Método del Codo."

    st.markdown(f"**Lectura rápida para K = {k_elegido}:** {calidad_txt}")

    col_sil_g, col_sil_e = st.columns([1.2, 1])

    with col_sil_g:
        df_sil = df_codo[df_codo["K"] >= 2]
        fig_sil, ax_sil = plt.subplots(figsize=(6.0, 3.6), dpi=110)
        colores_barras = ["#dc2626" if k == k_elegido else "#60a5fa" for k in df_sil["K"]]
        ax_sil.bar(df_sil["K"].astype(str), df_sil["Silueta"], color=colores_barras, alpha=0.9)
        for idx_b, fila_b in enumerate(df_sil.itertuples()):
            ax_sil.text(idx_b, fila_b.Silueta + 0.02, f"{fila_b.Silueta:.2f}", ha="center", fontsize=9, fontweight="bold")
        ax_sil.set_ylim(0, 1.0)
        ax_sil.set_xlabel("Número de grupos (K)")
        ax_sil.set_ylabel("Coeficiente de Silueta")
        ax_sil.set_title("Coeficiente de Silueta para distintos K (en rojo tu K actual)", fontweight="bold")
        ax_sil.grid(axis="y", linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_sil, use_container_width=True)
        plt.close(fig_sil)

    with col_sil_e:
        st.markdown(
            """
            <div class="caja-profe">
            <b>📏 ¿Qué mide cada métrica?</b>
            <ul>
              <li><b>Inercia:</b> mide qué tan "apretados" están los clientes alrededor de su centroide.
                  Mientras más baja, más compactos son los grupos. <i>Cuidado:</i> por sí sola siempre favorece K muy grandes.</li>
              <li><b>Coeficiente de Silueta (de -1 a +1):</b> compara qué tan cerca está cada cliente de su propio grupo
                  frente al grupo vecino más cercano:
                  <ul>
                    <li>Cerca de <b>+1</b>: grupos muy claros y separados.</li>
                    <li>Cerca de <b>0</b>: los grupos se tocan o se confunden.</li>
                    <li>Menor que <b>0</b>: clientes posiblemente mal ubicados.</li>
                  </ul>
              </li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# PESTAÑA 3: COMPARACIÓN FINAL Y PREGUNTAS DE REPASO
# ==============================================================================
with tab3:
    st.header("⚖️ Comparación Final: Supervisado vs No Supervisado")

    st.markdown(
        "Ahora que viste ambos enfoques funcionar por dentro, aquí tienes el **resumen maestro** "
        "para distinguirlos sin dudas."
    )

    tabla_comparativa = pd.DataFrame(
        {
            "Aspecto": [
                "¿Qué datos necesita?",
                "¿Qué pregunta responde?",
                "¿Cómo se evalúa?",
                "Ventajas",
                "Desventajas",
                "Ejemplo real",
            ],
            "Aprendizaje Supervisado": [
                "Datos CON etiquetas (características X + respuesta correcta conocida y).",
                "«Dado un caso nuevo, ¿cuál será su categoría o valor?» (Predecir).",
                "Comparando las predicciones con las respuestas reales en datos de prueba (Exactitud, Precisión, Recall, Matriz de confusión).",
                "Métricas claras y objetivas; muy preciso para predecir decisiones concretas.",
                "Conseguir y etiquetar miles de datos puede ser caro, lento o requerir expertos humanos.",
                "Detectar si un correo es spam o no, predecir si un cliente cancelará su suscripción o aprobar un crédito.",
            ],
            "Aprendizaje No Supervisado": [
                "Datos SIN etiquetas (solo características X; no hay respuestas previas).",
                "«¿Qué patrones, segmentos o grupos escondidos existen en estos datos?» (Descubrir).",
                "Midiendo qué tan compactos y separados quedan los grupos (Inercia, Método del Codo, Coeficiente de Silueta) y si tienen sentido para el negocio.",
                "No necesita datos etiquetados; excelente para explorar datos desconocidos y descubrir segmentos ocultos.",
                "No existe una única «respuesta correcta»; requiere criterio humano para elegir K e interpretar los grupos.",
                "Segmentar clientes de un supermercado por hábitos de compra, agrupar noticias por tema o detectar transacciones inusuales.",
            ],
        }
    )

    st.table(tabla_comparativa.set_index("Aspecto"))

    st.divider()

    # --------------------------------------------------------------------------
    # 3 PREGUNTAS DE REPASO CON RESPUESTA Y EXPLICACIÓN
    # --------------------------------------------------------------------------
    st.subheader("🎓 3 preguntas de repaso para comprobar que entendiste")
    st.markdown("Elige tu respuesta en cada pregunta y comprueba la explicación del profesor.")

    # Pregunta 1
    st.markdown("#### Pregunta 1")
    p1 = st.radio(
        "Un hospital tiene 5,000 radiografías que ya fueron revisadas por médicos y marcadas como 'Con neumonía' o 'Sana', "
        "y quiere crear un sistema que diagnostique radiografías nuevas. ¿Qué tipo de aprendizaje debe usar?",
        [
            "Aprendizaje Supervisado",
            "Aprendizaje No Supervisado",
        ],
        index=None,
        key="preg_1",
    )
    if p1 is not None:
        if p1 == "Aprendizaje Supervisado":
            st.success("✅ ¡Correcto! Existen etiquetas previas ('Con neumonía' / 'Sana') y el objetivo es predecir casos nuevos.")
        else:
            st.error("❌ Casi. Aquí SÍ tenemos la respuesta correcta marcada por los médicos, así que corresponde a Aprendizaje Supervisado.")

    with st.expander("📖 Ver respuesta y explicación (Pregunta 1)"):
        st.write(
            "**Respuesta correcta: Aprendizaje Supervisado.** "
            "Porque cada radiografía histórica ya tiene su etiqueta conocida (diagnóstico médico) y el modelo "
            "aprenderá de esos ejemplos para clasificar pacientes nuevos."
        )

    # Pregunta 2
    st.markdown("#### Pregunta 2")
    p2 = st.radio(
        "Una plataforma de streaming tiene datos de horas vistas, géneros favoritos y horarios de conexión de 100,000 usuarios, "
        "pero NO tiene ninguna categoría asignada. Quiere descubrir perfiles de espectadores parecidos para diseñar campañas. ¿Qué enfoque corresponde?",
        [
            "Aprendizaje Supervisado (Clasificación)",
            "Aprendizaje No Supervisado (Clustering)",
        ],
        index=None,
        key="preg_2",
    )
    if p2 is not None:
        if p2 == "Aprendizaje No Supervisado (Clustering)":
            st.success("✅ ¡Exacto! No hay etiquetas previas; queremos descubrir grupos naturales de usuarios parecidos.")
        else:
            st.error("❌ Piénsalo de nuevo: no existe una columna con la respuesta correcta, así que no podemos entrenar un clasificador supervisado.")

    with st.expander("📖 Ver respuesta y explicación (Pregunta 2)"):
        st.write(
            "**Respuesta correcta: Aprendizaje No Supervisado (Clustering).** "
            "No tenemos una etiqueta objetivo que predecir; buscamos que un algoritmo como K-Means descubra "
            "grupos de usuarios con hábitos similares por sí solo."
        )

    # Pregunta 3
    st.markdown("#### Pregunta 3")
    p3 = st.radio(
        "¿Por qué en Aprendizaje Supervisado separamos el 20% de los datos para prueba, mientras que en K-Means usamos el Método del Codo y la Silueta?",
        [
            "Porque en Supervisado tenemos respuestas reales para comprobar si acertó en datos nuevos; en No Supervisado no hay respuestas reales, así que medimos qué tan compactos y separados quedaron los grupos.",
            "Porque K-Means no funciona si separas el 20% de los datos.",
            "En realidad da igual; la matriz de confusión y la exactitud también se usan normalmente en K-Means sin etiquetas.",
        ],
        index=None,
        key="preg_3",
    )
    if p3 is not None:
        if p3.startswith("Porque en Supervisado tenemos respuestas reales"):
            st.success("✅ ¡Brillante! Has captado la diferencia esencial en cómo se evalúa cada paradigma.")
        else:
            st.error("❌ Revisa la tabla comparativa: sin etiquetas reales no puedes construir una matriz de confusión ni calcular exactitud.")

    with st.expander("📖 Ver respuesta y explicación (Pregunta 3)"):
        st.write(
            "**Respuesta correcta: La primera opción.** "
            "En Aprendizaje Supervisado evaluamos el desempeño comparando las predicciones con etiquetas reales en un "
            "conjunto de prueba no visto (evitando que el modelo memorice). En Aprendizaje No Supervisado no existen "
            "etiquetas verdaderas contra las cuales comparar, por lo que evaluamos la geometría de los grupos "
            "(inercia / método del codo y coeficiente de silueta)."
        )

    st.markdown(
        """
        <div class="caja-exito">
        <b>🎉 ¡Felicidades!</b> Ya tienes una comprensión visual y práctica de cómo funciona el Machine Learning
        por dentro. Te invito a volver a las pestañas 1 y 2, mover los sliders y experimentar con distintos valores
        de <b>K</b> y de clientes nuevos para afianzar tu intuición.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# PESTAÑA 4: APRENDE DEL CÓDIGO (CÓMO PENSAR Y PROGRAMAR MACHINE LEARNING)
# ==============================================================================
with tab4:
    st.header("💻 Aprende del Código: Cómo está construido y cómo pensar en ML")

    st.markdown(
        """
        <div class="caja-profe">
        <b>👨‍🏫 Objetivo de esta pestaña:</b><br>
        No basta con ver los gráficos funcionando: aquí vas a abrir el «capó» de <code>app.py</code>
        para entender <b>cómo está organizado el archivo</b>, <b>cómo pensar paso a paso</b> antes de programar,
        <b>cómo se obtienen los datos</b>, <b>cómo se entrena un clasificador</b>, <b>por qué se eligió cada tipo de gráfica</b>
        y resolver <b>ejercicios prácticos</b> para empezar a escribir tus propios programas.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # 4.1 CÓMO PENSAR ANTES DE ESCRIBIR UNA SOLA LÍNEA DE CÓDIGO
    # --------------------------------------------------------------------------
    st.subheader("1️⃣ Cómo debes pensar para resolver un problema de Machine Learning")
    st.markdown(
        "Un error muy común al empezar es abrir Python y escribir código sin un plan. "
        "Antes de programar, un profesional siempre responde estas **6 preguntas en orden**:"
    )

    mapa_mental = pd.DataFrame(
        {
            "Paso": [
                "Paso 1: Pregunta de negocio",
                "Paso 2: Inventario de datos",
                "Paso 3: ¿Hay etiqueta?",
                "Paso 4: Preparar y dividir",
                "Paso 5: Entrenar y evaluar",
                "Paso 6: Graficar y explicar",
            ],
            "Pregunta que debes hacerte": [
                "¿Qué decisión quiero mejorar? (Ej.: saber quién comprará o qué tipos de clientes tengo).",
                "¿Qué columnas describen cada caso y de dónde salen? (CSV, Excel, base de datos o datos sintéticos).",
                "¿Tengo una columna con la «respuesta correcta» del pasado?",
                "¿Hay valores vacíos, escalas muy distintas (edad vs dólares) o riesgo de hacer trampa al evaluar?",
                "¿Qué modelo sencillo pruebo primero y con qué métrica sé si es bueno?",
                "¿Qué gráfica muestra mejor lo que encontró el modelo a alguien que no sabe programar?",
            ],
            "Cómo se traduce a código en Python": [
                "Define el objetivo y las columnas clave antes de importar modelos.",
                "pd.read_csv('archivo.csv') o make_classification() / make_blobs() para practicar.",
                "Sí → Clasificación/Regresión (Supervisado). No → Clustering como K-Means (No Supervisado).",
                "train_test_split(..., test_size=0.2, stratify=y) y StandardScaler() dentro de un Pipeline.",
                "modelo.fit(X_train, y_train) → modelo.predict(X_test) → accuracy, precision, recall o silueta.",
                "matplotlib: scatter para puntos, bar para conteos, plot para evolución, imshow para matrices.",
            ],
        }
    )
    st.table(mapa_mental.set_index("Paso"))

    st.divider()

    # --------------------------------------------------------------------------
    # 4.2 CÓMO ESTÁ SECCIONADO app.py + VISOR EN VIVO DE FUNCIONES REALES
    # --------------------------------------------------------------------------
    st.subheader("2️⃣ Cómo está seccionado este programa (`app.py`)")

    st.markdown(
        "Todo este portal vive en **un solo archivo ordenado de arriba hacia abajo**, separado en bloques "
        "claros para que sea fácil de leer, mantener y reutilizar:"
    )

    secciones_app = pd.DataFrame(
        {
            "Bloque en app.py": [
                "1. Importaciones y configuración",
                "2. Generación de datos sintéticos",
                "3. Funciones de gráficos y ML (Supervisado)",
                "4. Funciones de gráficos y ML (No Supervisado)",
                "5. Encabezado y Pestañas (Interfaz)",
                "6. Contenido de cada pestaña (tab1 a tab5)",
            ],
            "Qué hace": [
                "Carga librerías (streamlit, sklearn, pandas, matplotlib, numpy), fija SEMILLA=42 y define estilos visuales.",
                "Crea los 200 clientes etiquetados (make_classification) y sin etiqueta (make_blobs) con @st.cache_data.",
                "Dibuja fronteras de decisión, matrices de confusión y ejecuta el entrenamiento paso a paso.",
                "Calcula Método del Codo y Silueta, corre K-Means iteración por iteración y traduce grupos a texto.",
                "Pinta el título principal, prepara df_sup y df_no_sup y crea las pestañas con st.tabs().",
                "Conecta sliders, botones y selectores con las funciones anteriores para mostrar resultados en vivo.",
            ],
            "Regla de oro de diseño": [
                "Toda la configuración va arriba del todo (st.set_page_config debe ser el primer comando de Streamlit).",
                "Separar la carga de datos en funciones con caché evita lentitud y desorden.",
                "Una función = una responsabilidad (si mañana mejoras un gráfico, solo editas esa función).",
                "Separar el cálculo matemático del dibujo facilita probar cada parte por separado.",
                "Mantener el flujo principal limpio hace que leer la app sea como leer un índice.",
                "Mezcla explicación pedagógica + control interactivo + resultado visual inmediato.",
            ],
        }
    )
    st.table(secciones_app.set_index("Bloque en app.py"))

    st.markdown("#### 🔍 Inspector en vivo: lee las funciones reales de `app.py`")
    st.caption(
        "Este visor extrae el código real directamente del archivo usando el módulo estándar `inspect` de Python, "
        "así siempre ves exactamente lo que el programa está ejecutando."
    )

    mapa_funciones = {
        "escalar_a_rango — Convertir números abstractos a edades y dólares reales": (
            escalar_a_rango,
            "Aplica una regla de tres (normalización Min-Max) para llevar cualquier rango numérico al mínimo y máximo que elijas, sin deformar la distribución original.",
        ),
        "generar_datos_supervisados — Crear los 200 clientes CON etiqueta": (
            generar_datos_supervisados,
            "Usa `make_classification` para fabricar datos realistas con 3 características y 1 etiqueta binaria (`Sí`/`No`), orientando las correlaciones para que tengan sentido comercial.",
        ),
        "generar_datos_no_supervisados — Crear los 200 clientes SIN etiqueta": (
            generar_datos_no_supervisados,
            "Usa `make_blobs` alrededor de 4 perfiles de consumo y omite por completo cualquier columna de respuesta correcta.",
        ),
        "graficar_frontera_decision — Cómo se dibuja la frontera 2D": (
            graficar_frontera_decision,
            "Crea una malla de miles de puntos ficticios (`np.meshgrid`), pregunta al modelo qué predice en cada punto y colorea el fondo con `contourf` y la línea de corte con `contour`.",
        ),
        "graficar_matriz_confusion — Cómo se pinta la matriz 2×2": (
            graficar_matriz_confusion,
            "Usa `ax.imshow` para colorear las 4 celdas según la cantidad de casos y coloca texto centrado con `ax.text` explicando VN, FP, FN y VP.",
        ),
        "ejecutar_entrenamiento_paso_a_paso — Cómo se anima el aprendizaje": (
            ejecutar_entrenamiento_paso_a_paso,
            "Entrena `SGDClassifier(loss='log_loss')` con `partial_fit` en rondas sucesivas (o árboles de profundidad 1 a 6) y guarda una «fotografía» de cada paso.",
        ),
        "calcular_codo_y_silueta — Cómo se evalúa qué K elegir": (
            calcular_codo_y_silueta,
            "Prueba K-Means desde K=1 hasta K=8 sobre los datos estandarizados y guarda la inercia y el coeficiente de silueta de cada K en un DataFrame.",
        ),
        "ejecutar_kmeans_iteraciones — K-Means programado a mano con NumPy": (
            ejecutar_kmeans_iteraciones,
            "Implementa explícitamente los 2 pasos clásicos de K-Means (asignar al centroide más cercano y recalcular el promedio) hasta que los centroides ya no se mueven.",
        ),
        "describir_grupos_en_palabras — Traducir números a perfiles humanos": (
            describir_grupos_en_palabras,
            "Compara los promedios de cada clúster contra los percentiles 33% y 66% globales para clasificar automáticamente cada grupo en bajo/medio/alto.",
        ),
    }

    func_elegida = st.selectbox(
        "Elige una función real de `app.py` para inspeccionar su código:",
        options=list(mapa_funciones.keys()),
        key="inspector_func_code",
    )
    objeto_func, resumen_func = mapa_funciones[func_elegida]
    st.info(f"**¿Qué hace esta función?** {resumen_func}")
    st.code(inspect.getsource(objeto_func), language="python")

    st.divider()

    # --------------------------------------------------------------------------
    # 4.3 CÓMO SE OBTIENEN Y PREPARAN LOS DATOS
    # --------------------------------------------------------------------------
    st.subheader("3️⃣ ¿Cómo se obtienen y preparan los datos?")

    col_dat1, col_dat2 = st.columns(2)
    with col_dat1:
        st.markdown("#### 🧪 A) Cómo lo hicimos aquí (datos sintéticos para aprender)")
        st.markdown(
            """
            Para que no tuvieras que descargar archivos externos ni lidiar con datos rotos al aprender,
            usamos dos generadores oficiales de `scikit-learn`:
            - `make_classification(...)` fabrica puntos agrupados en dos clases separables (`0` y `1`) con un `6%` de ruido (`flip_y=0.06`) para que existan casos realistas difíciles.
            - `make_blobs(...)` fabrica nubes de puntos alrededor de 4 centros definidos, sin etiqueta.
            - `random_state=42` congela el generador aleatorio para que cada vez que abras la app salgan **exactamente los mismos 200 clientes**.
            """
        )
        st.code(
            """# 1. Generamos 200 clientes sintéticos con 3 variables informativas
X_raw, y = make_classification(
    n_samples=200,      # Cantidad de filas (clientes)
    n_features=3,       # Cantidad de columnas de entrada
    n_informative=3,    # Las 3 columnas aportan señal real
    n_redundant=0,      # Sin columnas repetidas
    class_sep=1.2,      # Qué tan separadas están las clases
    flip_y=0.06,        # 6% de casos atípicos (ruido realista)
    random_state=42,    # Semilla fija = resultados reproducibles
)

# 2. Convertimos a rangos humanos (años, dólares, visitas)
edad = np.round(escalar_a_rango(X_raw[:, 0], 18, 68)).astype(int)""",
            language="python",
        )

    with col_dat2:
        st.markdown("#### 📂 B) Cómo lo harás mañana con datos reales (CSV / Excel)")
        st.markdown(
            """
            En un proyecto real de empresa, lo único que cambia es el **origen** de la tabla `df`.
            El resto del flujo (dividir, escalar, entrenar, evaluar) es **exactamente igual**:
            1. Lees el archivo con `pandas` (`read_csv` o `read_excel`).
            2. Revisas columnas, tipos y valores faltantes (`df.info()`, `df.isna().sum()`).
            3. Separas las pistas (`X`) de la respuesta (`y`).
            """
        )
        st.code(
            """import pandas as pd

# 1. Cargar datos reales desde un archivo CSV o Excel
df = pd.read_csv("clientes_tienda.csv")

# 2. Exploración rápida y limpieza básica
df = df.dropna(subset=["Edad", "Ingreso", "Visitas", "Compro"])

# 3. Separar pistas (X) y etiqueta objetivo (y)
columnas_x = ["Edad", "Ingreso", "Visitas"]
X = df[columnas_x]
y = (df["Compro"] == "Sí").astype(int)  # Convertir texto a 0 y 1""",
            language="python",
        )

    st.divider()

    # --------------------------------------------------------------------------
    # 4.4 CÓMO SE COMIENZA A CLASIFICAR (Y A AGRUPAR) EN SCIKIT-LEARN
    # --------------------------------------------------------------------------
    st.subheader("4️⃣ ¿Cómo se comienza a clasificar? El patrón universal de `scikit-learn`")

    st.markdown(
        """
        <div class="caja-profe">
        <b>💡 El gran secreto de scikit-learn:</b> casi todos los modelos se usan exactamente igual con 3 verbos:
        <b><code>.fit()</code></b> (aprender), <b><code>.predict()</code></b> (predecir categoría) y
        <b><code>.predict_proba()</code></b> (calcular probabilidad). Si dominas este patrón, puedes cambiar de modelo
        modificando una sola línea.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.code(
        """from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# PASO 1: Dividir en Entrenamiento (80%) y Prueba (20%)
# stratify=y asegura que la proporción de Sí/No sea igual en ambas partes.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# PASO 2: Definir los modelos
# Usamos Pipeline para que StandardScaler calcule la media y desviación SOLO con X_train
# (evitando 'data leakage' o fuga de información del examen hacia el entrenamiento).
modelo_log = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(random_state=42)),
])
modelo_arbol = DecisionTreeClassifier(max_depth=4, random_state=42)

# PASO 3: Entrenar (el modelo busca reglas matemáticas en los 160 clientes)
modelo_log.fit(X_train, y_train)
modelo_arbol.fit(X_train, y_train)

# PASO 4: Evaluar con los 40 clientes que NUNCA vio
y_pred = modelo_log.predict(X_test)
print("Exactitud:", accuracy_score(y_test, y_pred))
print("Precisión:", precision_score(y_test, y_pred))
print("Recall:   ", recall_score(y_test, y_pred))
print("Matriz:\n", confusion_matrix(y_test, y_pred))

# PASO 5: Predecir un cliente nuevo (con probabilidad)
cliente_nuevo = pd.DataFrame([{"Edad": 35, "Ingreso mensual ($)": 3200, "Visitas al mes": 14}])
probabilidad_compra = modelo_log.predict_proba(cliente_nuevo)[0, 1]""",
        language="python",
    )

    with st.expander("🧩 ¿Y en qué cambia el código cuando pasamos a K-Means (No Supervisado)?"):
        st.markdown(
            """
            Fíjate en las **2 diferencias clave** en el código:
            1. **No hay `y` ni `train_test_split`:** pasamos directamente todas las columnas `X` escaladas.
            2. **Usamos `.fit_predict(X_esc)`** para que encuentre los grupos y nos devuelva el número de clúster (`0, 1, 2...`) de cada cliente.
            """
        )
        st.code(
            """from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Estandarizar es OBLIGATORIO en K-Means porque usa distancias euclidianas
escalador = StandardScaler()
X_esc = escalador.fit_transform(df_no_sup[["Edad", "Ingreso mensual ($)", "Gasto anual ($)"]])

# 2. Entrenar y obtener el grupo de cada cliente
kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
grupos = kmeans.fit_predict(X_esc)

# 3. Medir calidad geométrica (sin etiquetas reales)
print("Inercia:", kmeans.inertia_)
print("Silueta:", silhouette_score(X_esc, grupos))""",
            language="python",
        )

    st.divider()

    # --------------------------------------------------------------------------
    # 4.5 CÓMO SE GENERAN LAS GRÁFICAS Y POR QUÉ SE ELIGIÓ CADA TIPO
    # --------------------------------------------------------------------------
    st.subheader("5️⃣ ¿Cómo se generan las gráficas y POR QUÉ se eligió cada tipo?")

    st.markdown(
        """
        En ciencia de datos **no elegimos gráficas al azar ni por estética**: cada tipo de gráfica responde
        a una pregunta específica. Aquí tienes el mapa exacto de todas las gráficas de esta app:
        """
    )

    tabla_graficas = pd.DataFrame(
        {
            "Gráfica en esta app": [
                "1. Barras apiladas (División 80/20)",
                "2. Dispersión simple (Mapa Train/Test y Clústeres)",
                "3. Dispersión + Contornos (Frontera de decisión)",
                "4. Matriz de confusión (Mapa de calor 2×2)",
                "5. Gráfico de líneas (Curva de aprendizaje y Método del Codo)",
                "6. Barras verticales (Coeficiente de Silueta por K)",
            ],
            "Función de Matplotlib": [
                "ax.bar(..., bottom=...)",
                "ax.scatter(x, y, c=..., marker=...)",
                "np.meshgrid() + ax.contourf() + ax.contour()",
                "ax.imshow(cm, cmap='Blues') + ax.text()",
                "ax.plot(x, y, marker='o')",
                "ax.bar(categorias, alturas)",
            ],
            "¿Por qué se eligió este tipo?": [
                "Permite comparar a la vez el tamaño total (160 vs 40) y verificar visualmente que la proporción Sí/No quedó balanceada en ambos bloques.",
                "Porque cada punto es una persona real ubicada según 2 variables numéricas; así el ojo humano ve nubes, cercanía, grupos y valores atípicos al instante.",
                "Porque un modelo de clasificación divide el plano en regiones. Colorear el fondo muestra la «mente» del modelo y deja ver exactamente dónde cae cada error.",
                "Porque los errores tienen 2 direcciones (Falso Positivo vs Falso Negativo). Una cuadrícula coloreada por intensidad resalta de inmediato dónde acierta y dónde falla.",
                "Porque el eje X tiene un orden secuencial (iteración 1→10 o K=1→8) y lo importante es ver la tendencia, pendiente o «quiebre» (codo) de la curva.",
                "Porque cada valor de K (2, 3, 4, 5, 6, 7, 8) es una opción discreta que queremos comparar por altura para identificar rápidamente cuál alcanza el pico más alto.",
            ],
        }
    )
    st.table(tabla_graficas.set_index("Gráfica en esta app"))

    col_truco1, col_truco2 = st.columns([1.15, 1])
    with col_truco1:
        st.markdown("#### 🎨 Cómo se dibuja una Frontera de Decisión paso a paso")
        st.code(
            """# 1. Creamos la figura y los ejes (siempre preferible usar fig, ax = plt.subplots)
fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=110)

# 2. Creamos una rejilla de puntos ficticios cubriendo todo el plano
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 110),
    np.linspace(y_min, y_max, 110),
)

# 3. Le preguntamos al modelo qué predice en cada puntito de la rejilla
Z_clase = modelo.predict(malla_df).reshape(xx.shape)

# 4. Pintamos el fondo (rojo = No, verde = Sí) y la línea punteada de frontera
ax.contourf(xx, yy, Z_clase, alpha=0.55, cmap=ListedColormap(["#fee2e2", "#dcfce7"]))
ax.contour(xx, yy, Z_prob, levels=[0.5], colors=["#1e293b"], linestyles="--")

# 5. Encima dibujamos los clientes reales (scatter) y mostramos en Streamlit
ax.scatter(X_test[eje_x], X_test[eje_y], c=y_test)
st.pyplot(fig, use_container_width=True)
plt.close(fig)  # ¡Muy importante cerrar la figura para liberar memoria RAM!""",
            language="python",
        )

    with col_truco2:
        st.markdown(
            """
            <div class="caja-profe">
            <b>🧭 Regla rápida para elegir gráfica en tus futuros proyectos:</b>
            <ul>
              <li><b>¿Quieres ver relación entre 2 números o detectar grupos?</b> → <code>ax.scatter()</code> (Dispersión).</li>
              <li><b>¿Quieres comparar cantidades entre categorías?</b> → <code>ax.bar()</code> (Barras).</li>
              <li><b>¿Quieres ver evolución en el tiempo, iteraciones o valores de K?</b> → <code>ax.plot()</code> (Líneas).</li>
              <li><b>¿Quieres ver distribución de 1 sola variable (ej. edades)?</b> → <code>ax.hist()</code> (Histograma).</li>
              <li><b>¿Quieres mostrar una tabla numérica donde el color ayude a leer magnitudes?</b> → <code>ax.imshow()</code> (Mapa de calor).</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # --------------------------------------------------------------------------
    # 4.6 EJERCICIOS PRÁCTICOS PARA APRENDER A PENSAR Y PROGRAMAR
    # --------------------------------------------------------------------------
    st.subheader("6️⃣ Ejercicios prácticos guiados (de pensar el problema a escribir el código)")
    st.markdown(
        "Intenta resolver cada ejercicio pensando primero en papel o en un archivo Python nuevo, "
        "y luego abre la **pista** y la **solución comentada** para comparar tu razonamiento."
    )

    # Ejercicio 1
    with st.expander("📝 Ejercicio 1 (Nivel inicial — Pensar los datos): Predecir si un cliente cancelará su gimnasio"):
        st.markdown(
            """
            **Escenario:** Eres dueño de un gimnasio y tienes un Excel con 500 socios del último año:
            `Edad`, `Meses_inscrito`, `Visitas_ultimo_mes`, `Cuota_mensual`, y una columna `Cancelo` (`Sí` / `No`).

            **Responde antes de abrir la solución:**
            1. ¿Es Aprendizaje Supervisado o No Supervisado? ¿Por qué?
            2. ¿Cuáles columnas son `X` y cuál es `y`?
            3. ¿Qué gráfica dibujarías primero para explorar si las visitas del último mes influyen en la cancelación?
            4. Si tu objetivo es llamar por teléfono a casi todos los socios en riesgo antes de que se vayan, ¿qué métrica te importa más vigilar: **Precisión** o **Recall**?
            """
        )
        if st.checkbox("Ver respuesta y razonamiento (Ejercicio 1)", key="sol_ej1"):
            st.success(
                """
                1. **Aprendizaje Supervisado (Clasificación binaria):** porque tenemos la columna histórica `Cancelo` (`Sí`/`No`).
                2. **`X`:** `Edad`, `Meses_inscrito`, `Visitas_ultimo_mes`, `Cuota_mensual`. **`y`:** `Cancelo` (convertida a `1` = Sí, `0` = No).
                3. **Gráfica inicial:** un gráfico de dispersión (`ax.scatter`) de `Meses_inscrito` vs `Visitas_ultimo_mes` coloreando por `Cancelo`, o un histograma comparando `Visitas_ultimo_mes` de quienes cancelaron vs quienes siguen.
                4. **Recall (Sensibilidad):** porque dejar escapar a un socio que sí iba a cancelar (Falso Negativo) cuesta mucho más que hacer una llamada amable a alguien que no pensaba irse.
                """
            )

    # Ejercicio 2
    with st.expander("💻 Ejercicio 2 (Nivel intermedio — Tu primer clasificador en Python): Entrenar y evaluar desde cero"):
        st.markdown(
            """
            **Reto:** Escribe un script corto en Python llamado `practica_clasificacion.py` que:
            1. Genere 300 muestras con `make_classification(n_samples=300, n_features=2, n_informative=2, n_redundant=0, random_state=7)`.
            2. Divida en **75% entrenamiento** y **25% prueba** usando `stratify=y`.
            3. Entrene un `DecisionTreeClassifier(max_depth=3, random_state=7)`.
            4. Imprima la exactitud (`accuracy_score`) y la matriz de confusión (`confusion_matrix`).
            """
        )
        if st.checkbox("Ver solución completa comentada (Ejercicio 2)", key="sol_ej2"):
            st.code(
                """from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Generar los 300 datos de práctica
X, y = make_classification(
    n_samples=300,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    random_state=7,
)

# 2. Dividir en 75% entrenamiento y 25% prueba conservando proporción de clases
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=7, stratify=y
)

# 3. Crear y entrenar el árbol con profundidad máxima 3
modelo = DecisionTreeClassifier(max_depth=3, random_state=7)
modelo.fit(X_train, y_train)

# 4. Predecir sobre el conjunto de prueba y evaluar
y_pred = modelo.predict(X_test)
print(f"Exactitud: {accuracy_score(y_test, y_pred) * 100:.1f}%")
print("Matriz de confusión:")
print(confusion_matrix(y_test, y_pred))""",
                language="python",
            )

    # Ejercicio 3
    with st.expander("📊 Ejercicio 3 (Nivel intermedio — Pensar y programar gráficas): Comparar árboles por profundidad"):
        st.markdown(
            """
            **Reto:** Quieres averiguar si un Árbol de Decisión de profundidad `1, 2, 3, 4, 5, 6, 7, 8` mejora
            o empieza a memorizar (sobreajuste) en tus datos de prueba.
            1. ¿Qué tipo de gráfica elegirías? (¿Barras, dispersión o líneas?)
            2. Escribe el bucle en Python que entrena cada profundidad y grafica entrenamiento vs prueba en la misma figura.
            """
        )
        if st.checkbox("Ver solución completa comentada (Ejercicio 3)", key="sol_ej3"):
            st.info("**Tipo de gráfica ideal:** gráfico de **líneas** (`ax.plot`), porque la profundidad va en orden secuencial (1→8) y queremos ver el punto exacto donde la curva de prueba deja de subir o empieza a caer.")
            st.code(
                """import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

profundidades = range(1, 9)
acc_train_lista = []
acc_test_lista = []

for d in profundidades:
    arbol = DecisionTreeClassifier(max_depth=d, random_state=42)
    arbol.fit(X_train, y_train)
    acc_train_lista.append(accuracy_score(y_train, arbol.predict(X_train)))
    acc_test_lista.append(accuracy_score(y_test, arbol.predict(X_test)))

fig, ax = plt.subplots()
ax.plot(profundidades, acc_train_lista, marker="o", label="Entrenamiento")
ax.plot(profundidades, acc_test_lista, marker="s", label="Prueba")
ax.set_xlabel("Profundidad máxima del árbol")
ax.set_ylabel("Exactitud")
ax.set_title("Detectar sobreajuste al aumentar la profundidad")
ax.legend()
ax.grid(True, linestyle=":")
plt.show()""",
                language="python",
            )

    # Ejercicio 4
    with st.expander("🧩 Ejercicio 4 (Nivel avanzado — Clustering con K-Means): Segmentar productos sin etiquetas"):
        st.markdown(
            """
            **Reto:** Tienes 150 productos con dos columnas: `Precio ($)` y `Unidades_vendidas_mes`.
            No tienes categorías asignadas. Quieres agruparlos con K-Means, encontrar el mejor `K` entre `2` y `6`
            usando el **Coeficiente de Silueta**, y dibujar los grupos con sus centroides.
            **Pregunta clave antes de programar:** ¿Qué paso debes hacer SIEMPRE antes de pasar `Precio` y `Unidades_vendidas` a K-Means?
            """
        )
        if st.checkbox("Ver solución completa comentada (Ejercicio 4)", key="sol_ej4"):
            st.info("**Paso obligatorio:** escalar con `StandardScaler()`, porque si el precio está en miles y las unidades en decenas, el precio dominaría toda la distancia euclidiana.")
            st.code(
                """import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Datos de ejemplo (sin etiquetas)
X_prod, _ = make_blobs(n_samples=150, centers=3, cluster_std=0.6, random_state=42)

# 2. Estandarizar siempre antes de K-Means
escalador = StandardScaler()
X_esc = escalador.fit_transform(X_prod)

# 3. Buscar el mejor K según el Coeficiente de Silueta
mejor_k, mejor_sil = 2, -1
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    etiquetas = km.fit_predict(X_esc)
    sil = silhouette_score(X_esc, etiquetas)
    print(f"K={k} -> Silueta={sil:.3f}")
    if sil > mejor_sil:
        mejor_sil, mejor_k = sil, k

# 4. Ajustar con el mejor K y graficar en un scatter con centroides
km_final = KMeans(n_clusters=mejor_k, n_init=10, random_state=42)
grupos = km_final.fit_predict(X_esc)
centroides = escalador.inverse_transform(km_final.cluster_centers_)

fig, ax = plt.subplots()
ax.scatter(X_prod[:, 0], X_prod[:, 1], c=grupos, cmap="tab10", alpha=0.8)
ax.scatter(centroides[:, 0], centroides[:, 1], c="black", marker="*", s=300, label="Centroides")
ax.set_title(f"Productos agrupados con K = {mejor_k} (Silueta = {mejor_sil:.2f})")
ax.legend()
plt.show()""",
                language="python",
            )


# ==============================================================================
# PESTAÑA 5: CÓMO SE CREÓ ESTE PORTAL WEB (GUÍA PRÁCTICA DE STREAMLIT)
# ==============================================================================
with tab5:
    st.header("🌐 Cómo se creó este Portal Web con Streamlit")

    st.markdown(
        """
        <div class="caja-profe">
        <b>👨‍🏫 ¿Pensabas que crear una página web interactiva requería HTML, CSS y JavaScript?</b><br>
        Con <b>Streamlit</b>, tú solo escribes <b>Python puro de arriba hacia abajo</b>. Streamlit levanta
        automáticamente un servidor local en tu computadora (<code>http://localhost:8501</code>) y convierte
        cada función de Python (<code>st.title</code>, <code>st.slider</code>, <code>st.pyplot</code>) en un
        elemento visual interactivo en tu navegador.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # 5.1 CÓMO FUNCIONA STREAMLIT POR DENTRO
    # --------------------------------------------------------------------------
    st.subheader("1️⃣ El modelo mental de Streamlit (entiende esto y dominarás el 80%)")

    col_m1, col_m2 = st.columns([1.2, 1])
    with col_m1:
        st.markdown(
            """
            A diferencia de un programa de consola tradicional que corre una vez y termina, Streamlit sigue este ciclo:
            1. Ejecutas `streamlit run app.py` (o haces doble clic en `Iniciar_Laboratorio_ML.vbs`).
            2. Streamlit lee `app.py` **desde la línea 1 hasta la última** y dibuja todo en el navegador.
            3. Cada vez que mueves un **slider**, cambias un **selector** o pulsas un **botón**, Streamlit **vuelve a ejecutar el archivo completo** usando el nuevo valor del control.
            4. Por eso en Streamlit **no necesitas escribir manejadores de eventos** (`onClick`, `addEventListener`): simplemente guardas el control en una variable normal (`edad = st.slider(...)`) y la usas en la línea siguiente.
            """
        )
    with col_m2:
        st.markdown(
            """
            <div class="caja-alerta">
            <b>⚡ Dos consecuencias súper importantes de este ciclo:</b>
            <ol>
              <li><b>Usa <code>@st.cache_data</code></b> en funciones lentas (como cargar CSVs grandes o calcular el Método del Codo) para que Streamlit recuerde el resultado y no lo repita en cada clic.</li>
              <li><b>Asigna <code>key="nombre_unico"</code></b> si tienes dos controles con el mismo texto en distintas pestañas, para que Streamlit sepa cuál es cuál.</li>
            </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # --------------------------------------------------------------------------
    # 5.2 LOS 7 LADRILLOS CON LOS QUE SE CONSTRUYÓ ESTE PORTAL
    # --------------------------------------------------------------------------
    st.subheader("2️⃣ Cómo se construyó cada parte de este portal (los 7 ladrillos)")

    ladrillos = [
        (
            "🧱 Ladrillo 1: Configuración de la página y estilos",
            "Lo primero del archivo configura el título de la pestaña del navegador, el ícono y el ancho completo (`layout='wide'`). Opcionalmente inyectamos unas pocas líneas de CSS para las cajas azules/naranjas/verdes.",
            """st.set_page_config(
    page_title="Laboratorio Visual de Machine Learning",
    page_icon="🧠",
    layout="wide",  # Aprovecha todo el ancho de la pantalla
)""",
        ),
        (
            "🧱 Ladrillo 2: Navegación por pestañas (`st.tabs`)",
            "En lugar de amontonar todo en una página interminable, `st.tabs([...])` crea pestañas limpias. Todo lo que escribas dentro de `with tab1:` aparece solo en la pestaña 1.",
            """tab1, tab2, tab3 = st.tabs([
    "🎯 1. Supervisado",
    "🧩 2. No Supervisado",
    "⚖️ 3. Comparación",
])

with tab1:
    st.header("Contenido de la primera pestaña")""",
        ),
        (
            "🧱 Ladrillo 3: Organización en columnas (`st.columns`) y separadores (`st.divider`)",
            "Para poner una tabla a la izquierda y su explicación a la derecha (como en el Paso 1), dividimos el espacio con `st.columns([1.45, 1])`. Los números indican la proporción de ancho.",
            """col_izq, col_der = st.columns([1.45, 1])

with col_izq:
    st.dataframe(df, use_container_width=True, height=380)

with col_der:
    st.info("Aquí va la explicación alineada al costado de la tabla.")

st.divider()  # Dibuja una línea horizontal para separar secciones""",
        ),
        (
            "🧱 Ladrillo 4: Controles interactivos (Widgets)",
            "Cada control visual devuelve un valor normal de Python (un número, un texto o `True`/`False`). Así funcionan el selector de registros, el slider de K y el simulador de cliente nuevo.",
            """# Slider devuelve un número entero
k = st.slider("Número de grupos (K):", min_value=2, max_value=6, value=4)

# Radio devuelve el texto de la opción elegida
vista = st.radio("Vista:", ["Primeros 15", "Últimos 15", "Todos (200)"], horizontal=True)

# Button devuelve True solo en el instante en que el usuario lo presiona
if st.button("▶️ Ejecutar análisis"):
    st.success(f"Analizando con K = {k}...")""",
        ),
        (
            "🧱 Ladrillo 5: Mostrar KPIs, tablas y gráficas de Matplotlib",
            "Usamos `st.metric` para números destacados (como Exactitud o Silueta), `st.dataframe` para tablas interactivas con scroll y ordenamiento, y `st.pyplot(fig)` para incrustar cualquier gráfico de Matplotlib.",
            """st.metric(label="Exactitud (Accuracy)", value="87.5%", delta="+2.5%")

fig, ax = plt.subplots()
ax.scatter(x, y)
st.pyplot(fig, use_container_width=True)
plt.close(fig)  # Buena práctica: libera memoria después de dibujar""",
        ),
        (
            "🧱 Ladrillo 6: Animaciones paso a paso (`st.empty` + `time.sleep`)",
            "¿Cómo hicimos que la frontera de decisión y los centroides de K-Means se muevan en vivo? Reservamos un espacio vacío con `zona = st.empty()` y, dentro de un bucle `for`, reemplazamos su contenido cada fracción de segundo.",
            """zona_grafica = st.empty()  # Espacio reservado que se puede sobrescribir

for paso in range(1, 6):
    with zona_grafica.container():
        st.write(f"Iteración actual: {paso}")
        # Aquí dibujas la gráfica del paso actual
    time.sleep(0.4)  # Pausa breve para que el ojo vea el movimiento""",
        ),
        (
            "🧱 Ladrillo 7: De tu código a un icono de Escritorio (`.venv` + `.vbs`)",
            "Para que tu proyecto no choque con otras librerías de Python se usa un entorno virtual (`.venv`) y un archivo `requirements.txt`. Finalmente, el script `Iniciar_Laboratorio_ML.vbs` ejecuta Streamlit en modo oculto (`--server.headless true`) y abre el navegador sin dejar ventanas negras abiertas.",
            """# En terminal (una sola vez para preparar el proyecto):
python -m venv .venv
.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt

# Para abrirlo manualmente cuando desarrollas:
streamlit run app.py""",
        ),
    ]

    for titulo_lad, desc_lad, codigo_lad in ladrillos:
        with st.expander(titulo_lad, expanded=False):
            st.markdown(desc_lad)
            st.code(codigo_lad, language="python")

    st.divider()

    # --------------------------------------------------------------------------
    # 5.3 LABORATORIO EN VIVO DE COMPONENTES STREAMLIT
    # --------------------------------------------------------------------------
    st.subheader("3️⃣ Laboratorio en vivo: mira el código y el resultado al mismo tiempo")
    st.markdown(
        "Elige un componente de Streamlit para ver **exactamente qué código lo crea** a la izquierda "
        "y **cómo funciona realmente en el navegador** a la derecha:"
    )

    demo_elegida = st.selectbox(
        "Elige un bloque de Streamlit para probar en vivo:",
        [
            "Slider + Cálculo en vivo",
            "Columnas + Tarjetas métricas (st.metric)",
            "Selector + Tabla filtrada (st.dataframe)",
            "Gráfica interactiva (st.pyplot + Matplotlib)",
        ],
        key="demo_streamlit_live",
    )

    col_demo_cod, col_demo_res = st.columns([1.05, 1])

    if demo_elegida == "Slider + Cálculo en vivo":
        with col_demo_cod:
            st.markdown("**Código Python:**")
            st.code(
                """precio = st.slider("Precio del producto ($)", 10, 500, 120)
descuento = st.slider("Descuento (%)", 0, 50, 15)
precio_final = precio * (1 - descuento / 100)

st.success(f"Precio final a pagar: ${precio_final:.2f}")""",
                language="python",
            )
        with col_demo_res:
            st.markdown("**Resultado interactivo en vivo:**")
            d_precio = st.slider("Precio del producto ($)", 10, 500, 120, key="demo_precio")
            d_desc = st.slider("Descuento (%)", 0, 50, 15, key="demo_desc")
            d_final = d_precio * (1 - d_desc / 100)
            st.success(f"Precio final a pagar: ${d_final:.2f}")

    elif demo_elegida == "Columnas + Tarjetas métricas (st.metric)":
        with col_demo_cod:
            st.markdown("**Código Python:**")
            st.code(
                """c1, c2, c3 = st.columns(3)
c1.metric("Clientes", "200", "+12 hoy")
c2.metric("Conversión", "49.0%", "+3.2%")
c3.metric("Ticket medio", "$84", "-$2")""",
                language="python",
            )
        with col_demo_res:
            st.markdown("**Resultado interactivo en vivo:**")
            dc1, dc2, dc3 = st.columns(3)
            dc1.metric("Clientes", "200", "+12 hoy")
            dc2.metric("Conversión", "49.0%", "+3.2%")
            dc3.metric("Ticket medio", "$84", "-$2")

    elif demo_elegida == "Selector + Tabla filtrada (st.dataframe)":
        with col_demo_cod:
            st.markdown("**Código Python:**")
            st.code(
                """filtro = st.radio("Filtrar por compra:", ["Todos", "Sí", "No"], horizontal=True)
if filtro == "Todos":
    df_f = df_sup[["Cliente_ID", "Edad", "Compró"]].head(10)
else:
    df_f = df_sup[df_sup["Compró"] == filtro][["Cliente_ID", "Edad", "Compró"]].head(10)

st.dataframe(df_f, use_container_width=True, hide_index=True, height=220)""",
                language="python",
            )
        with col_demo_res:
            st.markdown("**Resultado interactivo en vivo:**")
            d_filtro = st.radio("Filtrar por compra:", ["Todos", "Sí", "No"], horizontal=True, key="demo_filtro_tbl")
            if d_filtro == "Todos":
                df_demo_f = df_sup[["Cliente_ID", "Edad", "Compró"]].head(10)
            else:
                df_demo_f = df_sup[df_sup["Compró"] == d_filtro][["Cliente_ID", "Edad", "Compró"]].head(10)
            st.dataframe(df_demo_f, use_container_width=True, hide_index=True, height=220)

    else:
        with col_demo_cod:
            st.markdown("**Código Python:**")
            st.code(
                """color = st.selectbox("Color de los puntos:", ["Azul", "Verde", "Naranja"])
mapa_col = {"Azul": "#2563eb", "Verde": "#16a34a", "Naranja": "#ea580c"}

fig, ax = plt.subplots(figsize=(5, 3))
ax.scatter(df_sup["Edad"], df_sup["Visitas al mes"], color=mapa_col[color], alpha=0.7)
ax.set_xlabel("Edad")
ax.set_ylabel("Visitas al mes")
st.pyplot(fig, use_container_width=True)
plt.close(fig)""",
                language="python",
            )
        with col_demo_res:
            st.markdown("**Resultado interactivo en vivo:**")
            d_col = st.selectbox("Color de los puntos:", ["Azul", "Verde", "Naranja"], key="demo_color_plt")
            mapa_col = {"Azul": "#2563eb", "Verde": "#16a34a", "Naranja": "#ea580c"}
            fig_demo, ax_demo = plt.subplots(figsize=(5, 3), dpi=100)
            ax_demo.scatter(df_sup["Edad"], df_sup["Visitas al mes"], color=mapa_col[d_col], alpha=0.7)
            ax_demo.set_xlabel("Edad")
            ax_demo.set_ylabel("Visitas al mes")
            ax_demo.grid(True, linestyle=":", alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig_demo, use_container_width=True)
            plt.close(fig_demo)

    st.divider()

    # --------------------------------------------------------------------------
    # 5.4 PLANTILLA MÍNIMA PARA CREAR TU PROPIO PORTAL DESDE CERO
    # --------------------------------------------------------------------------
    st.subheader("4️⃣ Tu plantilla lista para crear tu próximo portal web desde cero")
    st.markdown(
        "Cuando quieras crear tu propia aplicación web en el futuro, guarda este código mínimo como "
        "`mi_primera_app.py`, ejecútalo con `streamlit run mi_primera_app.py` y ve añadiendo secciones poco a poco:"
    )

    st.code(
        """# mi_primera_app.py — Plantilla base de un portal web con Streamlit
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# 1. Configuración general de la página (siempre al principio)
st.set_page_config(page_title="Mi Primera App Web", page_icon="🚀", layout="wide")

# 2. Título e introducción
st.title("🚀 Mi Primer Portal Web en Python")
st.write("Escribe aquí el objetivo de tu aplicación.")

# 3. Datos de ejemplo (luego puedes cambiarlo por pd.read_csv('tus_datos.csv'))
datos = pd.DataFrame({
    "Mes": ["Ene", "Feb", "Mar", "Abr", "May"],
    "Ventas": [120, 150, 180, 140, 210],
})

# 4. Dividir la pantalla en 2 columnas
col1, col2 = st.columns(2)

with col1:
    st.subheader("Tabla de datos")
    meta = st.slider("Meta mensual de ventas:", min_value=100, max_value=250, value=160)
    st.dataframe(datos, use_container_width=True, hide_index=True)

with col2:
    st.subheader("Gráfica comparativa")
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    colores = ["#16a34a" if v >= meta else "#94a3b8" for v in datos["Ventas"]]
    ax.bar(datos["Mes"], datos["Ventas"], color=colores)
    ax.axhline(meta, color="#dc2626", linestyle="--", label=f"Meta ({meta})")
    ax.set_ylabel("Ventas")
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)""",
        language="python",
    )

    st.markdown(
        """
        <div class="caja-exito">
        <b>🗺️ Tu receta de 4 pasos para construir tu propia app web la próxima vez:</b>
        <ol>
          <li><b>Crea una carpeta nueva</b> y dentro un archivo <code>app.py</code> con la plantilla anterior.</li>
          <li><b>Empieza por los datos:</b> muéstralos primero con <code>st.dataframe(df)</code> para asegurarte de que cargan bien.</li>
          <li><b>Agrega 1 control + 1 gráfica a la vez:</b> guarda el archivo y recarga el navegador (Streamlit detecta cambios al instante).</li>
          <li><b>Organiza en pestañas (<code>st.tabs</code>) y columnas (<code>st.columns</code>)</b> cuando tu app crezca, igual que hicimos en este laboratorio.</li>
        </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )
