# Proyecto 12: Ojo Clínico — Clasificación y Recuperación de Células Sanguíneas

* **Asignatura:** Algoritmos y Arquitecturas para el Procesado de Imágenes (Curso 2026-2027)
* **Titulación:** Grado en Ciencia de Datos e Inteligencia Artificial — Universidad Politécnica de Madrid (UPM)
* **Grupo:** E
* **Autores:** Nicolás Sánchez Castelo y Gabriel Lionel Ccama Rodas
* **Número de reto:** Proyecto 12 (*Ojo Clínico*)

* **Enlace al notebook en colab:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicsancas/AAPI-GrupoE/blob/main/Proyecto12_OjoClinico.ipynb)
* **Enlace a la carpeta de onedrive:** [https://upm365-my.sharepoint.com/:f:/g/personal/nicolas_sanchezc_alumnos_upm_es/IgC9wQh0jRYfRI1Y1g_2JyW4AbjlZ1_iWKXYOVNNSEu0yWM?e=cdPKaZ](https://upm365-my.sharepoint.com/:f:/g/personal/nicolas_sanchezc_alumnos_upm_es/IgC9wQh0jRYfRI1Y1g_2JyW4AbjlZ1_iWKXYOVNNSEu0yWM?e=CAmU4w)
* **Enlace al vídeo de la demo:** https://upm365-my.sharepoint.com/:v:/g/personal/nicolas_sanchezc_alumnos_upm_es/IQDz5fA0CLYOQKDhy1L2pYAOAQNe00KTmwR4JDGD82IUWyQ?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=MtuWzW

---

## 1. Descripción del Reto y Solución

**Pregunta del reto:** *¿Se reconoce el tipo de célula sanguínea por su color y su forma? ¿Qué tipos celulares se parecen tanto que ni la máquina ni los humanos los separan fácilmente?*

En este proyecto abordamos la clasificación y recuperación por similitud de células sanguíneas sobre imágenes de microscopía óptica de baja resolución ($28 \times 28$ píxeles) sin entrenar redes profundas desde cero:

1. **Bloque A (Extracción de características):** Segmentamos el núcleo celular mediante umbralización de Otsu sobre el canal de saturación ($S$) del espacio HSV y extraemos un vector de **50 descriptores clásicos** (5 de forma/morfología, 30 de color y momentos estadísticos en RGB y CIELab, y 15 de textura mediante GLCM y LBP uniforme). Comparamos su rendimiento frente a embeddings preentrenados congelados de **ResNet50 (2048D)** y **CLIP ViT-B/32 (512D)** utilizando clasificadores ligeros (**kNN** y **SVM RBF**) y proyección **t-SNE**.
2. **Bloque B (Anotación semántica *Zero-Shot*):** Evaluamos el etiquetado automático *zero-shot* con **CLIP ViT-B/32** diseñando dos familias de *prompts* (terminología clínica vs. descripciones visuales de forma y color) y analizamos sus limitaciones en imagen médica de baja resolución.
3. **Bloque C (Indexado vectorial y resolución del reto):** Construimos un índice **FAISS (`IndexFlatIP`)** con similitud coseno para recuperación de vecinos más cercanos, comparamos los tiempos de consulta frente a búsqueda exhaustiva y analizamos la matriz de confusión para identificar los pares celulares con mayor solapamiento morfológico y cromático.

---

## 2. Dataset y Enlace de Descarga (OneDrive)

* **Fuente original:** **BloodMNIST** perteneciente a la colección **MedMNIST v2** ([Yang et al., *MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data, 2023](https://medmnist.com/)).
* **Subconjunto utilizado:** **10.000 imágenes RGB** ($28 \times 28 \times 3$) en 8 clases celulares (`basophil`, `eosinophil`, `erythroblast`, `immature granulocytes (IG)`, `lymphocyte`, `monocyte`, `neutrophil`, `platelet`), previamente deduplicadas mediante hashes SHA-256 (`bloodmnist_cleaned.npz`) y muestreadas de forma estratificada (`SEED = 42`) respetando la proporción oficial **7:1:2**:
  * **Train:** 7.000 imágenes
  * **Val:** 1.000 imágenes (selección de hiperparámetros: $k = 21$ en kNN y $C = 10.0$ en SVM RBF)
  * **Test:** 2.000 imágenes
* **Enlace al dataset en OneDrive (~33,8 MB):** [Descargar `bloodmnist_cleaned.npz`](https://upm365-my.sharepoint.com/:u:/g/personal/nicolas_sanchezc_alumnos_upm_es/IQA5L3W2n0xSQr4Ii6yC-DfBAdQ1I6cADDBT4JLs07FU7GQ?e=gx0HID) *(descarga automática integrada en el cuaderno)*.

---

## 3. Resultados Principales (Test Set, $N = 2.000$)

### Bloque A: Comparativa de Representaciones y Clasificadores

| Espacio de Características | Dimensión | kNN (k=21) Accuracy | kNN Macro-F1 | SVM RBF (C=10) Accuracy | SVM RBF Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Clásico: Forma / Morfología | 5D | 60.15 % | 55.07 % | 62.85 % | 58.16 % |
| 2. Clásico: Color y Momentos | 30D | **84.20 %** | **81.76 %** | 92.35 % | 91.41 % |
| 3. Clásico: Textura GLCM + LBP | 15D | 51.70 % | 47.70 % | 63.65 % | 62.09 % |
| **4. Clásico: Fusión Completa** | **50D** | 84.00 % | 81.47 % | **92.70 %** | **91.76 %** |
| 5. Profundo: CLIP ViT-B/32 | 512D | 75.45 % | 71.47 % | 88.20 % | 86.38 % |
| 6. Profundo: ResNet50 | 2048D | 76.65 % | 73.56 % | 88.90 % | 87.67 % |

### Bloque B: Anotación Semántica *Zero-Shot* con CLIP ViT-B/32

| Estrategia de Prompts | N.º Prompts / Clase | Accuracy (%) | Macro-F1 (%) |
| :--- | :---: | :---: | :---: |
| Versión 1 (Descripción Clínica) | 2 | 8.10 % | 2.69 % |
| Versión 2 (Descripción Visual) | 3 | **12.20 %** | **9.07 %** |

### Bloque C: Indexado Vectorial con FAISS (`IndexFlatIP`) vs. Búsqueda Exhaustiva

| Espacio Indexado | Accuracy (%) | Macro-F1 (%) | Tiempo FAISS (2.000 cons.) | Tiempo Exhaustivo | Aceleración |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Descriptores Clásicos (50D)** | **84.45 %** | **81.97 %** | **121.78 ms** (0.0609 ms/cons.) | 132.71 ms | 1.09x |
| CLIP ViT-B/32 (512D) | 75.20 % | 71.29 % | 130.22 ms (0.0651 ms/cons.) | 234.29 ms | **1.80x** |
| ResNet50 (2048D) | 76.25 % | 73.42 % | 642.92 ms (0.3215 ms/cons.) | 605.96 ms | 0.94x |

### Conclusiones Clave del Reto
* **Ganador:** La **fusión de 50 descriptores clásicos + SVM RBF ($C=10.0$)** alcanza **92.70% de accuracy** (**91.76% Macro-F1**), superando a los embeddings congelados de ResNet50 y CLIP gracias a la captura explícita de la tinción nuclear en HSV/Lab y de la morfología segmentada en baja resolución ($28 \times 28$).
* **Pares celulares más difíciles de separar:** Mientras que clases como `platelet` alcanzan **275/275 aciertos** (100%), la mayor confusión se concentra alrededor de **`immature granulocytes (IG)`**:
  1. `immature granulocytes (IG)` $\leftrightarrow$ `monocyte`: **40 confusiones** (23 monocitos predichos como IG y 17 IG como monocitos).
  2. `basophil` $\leftrightarrow$ `immature granulocytes (IG)`: **21 confusiones** (10 y 11).
  3. `immature granulocytes (IG)` $\leftrightarrow$ `neutrophil`: **19 confusiones** (9 y 10).

---

## 4. Estructura del Repositorio y Reproducibilidad

```text
├── Proyecto12_OjoClinico.ipynb   # Cuaderno principal ejecutable de principio a fin con salidas guardadas
├── Proyecto12_OjoClinico.pdf     # Diapositivas de la presentación en PDF
├── requirements.txt              # Dependencias de Python necesarias
└── README.md                     # Documentación del proyecto y resultados
