# Reconocimiento Corporal

Sistema de visión por computadora para evaluar en tiempo real la ejecución de
**Plank** y **Hollow Body Hold**. El alcance actual es clasificación binaria por
ventana temporal: `correct` frente a `incorrect`. No diagnostica errores
biomecánicos específicos ni sustituye una evaluación profesional.

Los modelos se entrenan y seleccionan en
[`notebooks_workflow/2_Entrenamiento.ipynb`](notebooks_workflow/2_Entrenamiento.ipynb).
En la última ejecución documentada, el ganador fue **SVM RBF** para ambos
ejercicios. La selección se marca provisional si algún participante aparece
con una sola clase o hay menos de 12 participantes; por eso los resultados
actuales siguen siendo experimentales.

## 1. Descripción general

El sistema transforma landmarks 3D de MediaPipe Pose en características
biomecánicas y estadísticas temporales. Los modelos usan exclusivamente esas
características para clasificar cada ventana; identificadores, etiquetas,
vista de cámara, ruta de origen y contadores de calidad se conservan para
trazabilidad, pero no se usan como predictores.

| Ejercicio | Modelo seleccionado | F1 macro (media ± SD, outer OOF) | Recall `incorrect` |
|---|---|---:|---:|
| Plank | SVM RBF | 0.805 ± 0.160 | 0.669 ± 0.285 |
| Hollow Body Hold | SVM RBF | 0.801 ± 0.268 | 0.895 ± 0.174 |

Las cifras se leen de los metadatos de los modelos y corresponden a las
predicciones out-of-fold de la validación externa. No representan una
validación clínica ni garantizan generalización a nuevas poblaciones.

## 2. Arquitectura del proyecto

```text
reconocimiento-corporal/
├── data/
│   ├── bronze/
│   │   ├── metadata/
│   │   │   ├── plank_metadata.csv
│   │   │   └── hollow_body_metadata.csv
│   │   └── videos/<exercise>/{correct,incorrect}/  # entrada local, no versionada
│   ├── silver/
│   │   ├── extracted_frames/<exercise>/<video_id>/frame_*.jpg
│   │   └── landmarks/<exercise>/
│   │       ├── <video_id>.parquet
│   │       └── *quality_observations.parquet
│   └── gold/
│       ├── plank_features.parquet
│       ├── hollow_body_features.parquet
│       └── *_feature_dictionary.json
├── models/
│   └── pose/pose_landmarker.task
├── notebooks_workflow/
│   ├── 1_Procesamiento.ipynb
│   ├── 2_Entrenamiento.ipynb
│   ├── 3_Camara.ipynb
│   └── modelos/
│       ├── plank_model.joblib
│       ├── plank_metadata.json
│       ├── hollow_body_model.joblib
│       └── hollow_body_metadata.json
└── requirements.txt
```

`notebooks_workflow/` contiene el flujo lineal vigente: procesamiento Bronze →
Silver → Gold, entrenamiento/evaluación y cámara en vivo. El notebook de
entrenamiento guarda un clasificador por ejercicio en
`notebooks_workflow/modelos/`; el notebook de cámara carga el artefacto según
el ejercicio seleccionado.

## 3. Instalación y configuración

La corrida documentada se realizó en Windows con Python **3.12.10**. El
repositorio no fija una versión mínima/máxima de Python ni incluye un lockfile;
`requirements.txt` declara rangos de dependencias. Se requiere una webcam y
permiso del sistema operativo para que OpenCV pueda acceder a ella únicamente
para la evaluación en vivo. La cámara física no se ha validado en esta
documentación.

```powershell
git clone https://github.com/Emiliano2606/reconocimiento-corporal.git
cd reconocimiento-corporal
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Las dependencias principales son MediaPipe, OpenCV, NumPy, Pandas, PyArrow,
scikit-learn, XGBoost, Joblib y Matplotlib. El notebook es opcional; Jupyter no
está incluido en `requirements.txt`.

El modelo MediaPipe Pose Landmarker Lite ya está versionado en
[`models/pose/pose_landmarker.task`](models/pose/pose_landmarker.task). Si se
elimina localmente, el código documenta la descarga oficial en
[Google Cloud Storage](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task).

**Datos fuente:** los videos crudos no están incluidos en Git (la carpeta
`videos/` está ignorada). La copia de trabajo usada para estos resultados
contenía 14 videos Plank y 17 Hollow Body, pero un clon limpio requiere obtener
los videos por separado y colocarlos en
`data/bronze/videos/<exercise>/{correct,incorrect}/`. Los CSV de metadata y
los artefactos derivados descritos abajo sí están versionados. La recolección
de los videos ocurrió fuera del pipeline reproducible del repositorio; por
tanto, este README describe el procesamiento a partir de los insumos Bronze
disponibles, no una captura de datos automatizada.

Metadata versionada: [Plank](data/bronze/metadata/plank_metadata.csv) ·
[Hollow Body Hold](data/bronze/metadata/hollow_body_metadata.csv).

## 4. Pipeline de datos

### Flujo general

```text
Bronze: videos crudos
  -> validación de nombres y metadata
  -> extracción de frames a 7 FPS

Silver: imágenes y landmarks
  -> Pose Landmarker de MediaPipe
  -> 33 World Landmarks por frame

Feature Engineering
  -> características geométricas por frame
  -> ventanas temporales de 2 segundos a 5 FPS
  -> seis estadísticas por característica

Gold: datasets de ventanas
  -> 48 predictores por ventana
  -> etiqueta correct/incorrect
  -> información de trazabilidad separada de los predictores

Modelos
  -> validación agrupada por participante
  -> imputación y escalado dentro de cada Pipeline
  -> clasificación binary
```

### a. Bronze: videos y metadata

Los videos originales se encuentran localmente en:

```text
data/bronze/videos/plank/{correct,incorrect}/
data/bronze/videos/hollow_body/{correct,incorrect}/
```

No están versionados en Git. La metadata se guarda en:

```text
data/bronze/metadata/plank_metadata.csv
data/bronze/metadata/hollow_body_metadata.csv
```

Cada archivo contiene `video_id`, `Participant_id`, `exercise` o `excercise`,
`label`, `camera_view`, `duration_in_seconds` y `fps`.

La transformación valida que:

- `good_*` esté en `correct/`.
- `bad_*` esté en `incorrect/`.
- El ejercicio, participante, etiqueta y vista del nombre coincidan con la metadata.
- El FPS y la duración calculados coincidan con el video.

Los nombres producen los IDs `P01`, `P02`, `P03`, etc.

Implementación:

- `src/preprocessing/preparation.py`: `_parse_video()`, `_video_properties()`, `create_exercise_metadata()` y `prepare_exercise()`.
- `src/pipeline.py`: coordinación de la preparación Bronze.

### b. Frames Silver

Los videos se muestrean a **7 FPS**. Por ejemplo, un video de 30 FPS conserva
aproximadamente un frame cada `30 / 7` frames originales.

Los JPEG se guardan en:

```text
data/silver/extracted_frames/plank/P01/frame_000001.jpg
data/silver/extracted_frames/hollow_body/P01/frame_000001.jpg
```

No se sobrescribe una extracción existente. Si los frames están completos se
conservan; si están incompletos o fueron muestreados con otra frecuencia, el
pipeline genera un error.

El índice original y el timestamp se reconstruyen a partir del FPS fuente:

```text
source_index = redondeo(sample_index * source_fps / 7)
timestamp_ms = source_index * 1000 / source_fps
```

Esto supone videos con tasa de cuadros constante.

Implementación:

- `src/preprocessing/preparation.py`: `extract_exercise_frames()` y `_expected_sample_count()`.

### c. Landmarks Silver

Cada frame se procesa con MediaPipe Pose Landmarker en modo `VIDEO`, utilizando:

```text
models/pose/pose_landmarker.task
```

Se genera un Parquet por video:

```text
data/silver/landmarks/plank/P01.parquet
data/silver/landmarks/hollow_body/P01.parquet
```

Cada fila corresponde a un frame y contiene identificadores, frame/timestamp,
etiqueta, vista de cámara, fuente del video y estado de la detección.

También contiene los **33 pose world landmarks**. Por cada landmark se guardan:

```text
x
y
z
visibility
presence
```

Por tanto, hay `33 × 5 = 165` columnas de landmarks.

Si no se detecta una pose:

- `pose_detected = false`.
- `landmark_count = 0`.
- Las coordenadas quedan como `null`.
- Nunca se reemplazan las coordenadas ausentes por cero.

La información de calidad se guarda en:

```text
data/silver/landmarks/<exercise>/quality_observations.parquet
data/silver/landmarks/<exercise>/feature_quality_observations.parquet
```

Implementación:

- `src/pose/landmarks.py`: detección, reconstrucción de timestamps, filas Silver y control de procesamiento.
- `src/preprocessing/quality_control.py`: validación de coordenadas, presencia, visibilidad y cantidad de landmarks.

### d. Características por frame

Los World Landmarks se convierten en características biomecánicas de forma independiente.

Las operaciones geométricas viven en `src/features/geometry.py`:

- Centroide de hombros, caderas, rodillas, tobillos, codos y muñecas.
- Distancia euclidiana 3D.
- Ángulo mediante producto punto.
- Distancia de un punto a una línea 3D.
- Componente vertical de la desviación respecto de una línea.

Las características específicas viven en `src/features/biomechanics.py`.

#### Plank

Se generan ocho características:

1. `shoulder_hip_ankle_angle`
2. `shoulder_hip_knee_angle`
3. `hip_knee_ankle_angle`
4. `shoulder_elbow_wrist_angle`
5. `elbow_shoulder_hip_angle`
6. `head_neck_alignment`
7. `hip_deviation_norm`
8. `hip_vertical_deviation_norm`

Las dos últimas miden la desviación de cadera respecto de una referencia corporal
y se normalizan con la longitud del torso.

#### Hollow Body Hold

Se generan ocho características:

1. `shoulder_hip_knee_angle`
2. `hip_knee_ankle_angle`
3. `torso_orientation`
4. `leg_elevation_angle`
5. `arm_alignment_angle`
6. `head_alignment_angle`
7. `shoulder_hip_distance_norm`
8. `hip_ankle_distance_norm`

MediaPipe no mide directamente el contacto lumbar con el suelo, por lo que no
existe una característica que represente dicho contacto.

Los landmarks World ya tienen como origen el centro de caderas. No se aplica
una traslación adicional.

### e. Ventanas temporales y datos Gold

Las características por frame se agrupan en [src/features/temporal.py](src/features/temporal.py).

Configuración:

- Ventanas de **2 segundos**.
- Frecuencia objetivo de **5 FPS**.
- Ventanas no solapadas.
- Tolerancia máxima de remuestreo de 100 ms.
- Mínimo de **5 frames válidos por característica**.
- Sin interpolación de landmarks ni características.

Una ventana tiene aproximadamente 10 posiciones objetivo. Para cada posición
se selecciona el frame real más cercano dentro de la tolerancia y sin reutilizarlo.

Las ventanas se forman por `video_id`, `label` y `error_type`, evitando mezclar
videos o etiquetas dentro de una misma ventana.

Para cada característica se calculan:

```text
mean
std
min
max
range
slope
```

La pendiente es la pendiente temporal OLS de la característica respecto a los
timestamps medidos desde el inicio de la ventana.

Si una característica no alcanza 5 observaciones válidas, sus seis estadísticas
quedan como `null` y se registra el motivo de insuficiencia.

### f. Datasets Gold

El orquestador [src/pipeline.py](src/pipeline.py) escribe:

```text
data/gold/plank_features.parquet
data/gold/hollow_body_features.parquet
data/gold/plank_feature_dictionary.json
data/gold/hollow_body_feature_dictionary.json
```

Una fila representa una ventana temporal e incluye:

- `video_id`
- `participant_id`
- `exercise`
- `camera_view`
- `source_video`
- `label`
- `error_type`
- `window_start_ms`
- `window_end_ms`
- `frame_ids`
- `n_sampled_frames`
- `n_valid_pose_frames`

No existe una columna `window_id`; una ventana se identifica por
`video_id + window_start_ms + window_end_ms`.

### g. Datos que reciben los modelos

Cada ejercicio tiene ocho características base:

```text
8 características × 6 estadísticas = 48 predictores
```

Las columnas de predicción tienen nombres como:

```text
shoulder_hip_ankle_angle_mean
shoulder_hip_ankle_angle_std
shoulder_hip_ankle_angle_min
shoulder_hip_ankle_angle_max
shoulder_hip_ankle_angle_range
shoulder_hip_ankle_angle_slope
```

No se usan como predictores:

- Participant_id.
- Video_id.
- Etiqueta.
- Vista de cámara.
- Ruta de origen.
- Timestamps.
- Frame IDs.
- Contadores `*_valid_frames`.
- `error_type`.

El entrenamiento vive en `notebooks_workflow/2_Entrenamiento.ipynb`.

Las transformaciones finales son:

1. Carga de los Parquet Gold.
2. Conversión de variables a numérico.
3. Conversión de infinitos a `null`.
4. Imputación por mediana dentro de cada fold.
5. Escalado opcional con `StandardScaler`.
6. Entrenamiento de los candidatos.

Logistic Regression y SVM usan escalado. Los modelos de árboles no lo usan.
Todos los pasos se ajustan dentro de un `sklearn.pipeline.Pipeline`.

### h. Validación y artefactos finales

La validación usa `StratifiedGroupKFold`, agrupado por `participant_id`:

- Cinco folds externos.
- Hasta tres folds internos.
- Semilla `42`.
- No se permite que un participante aparezca en train y validación.
- Train y validación deben contener ambas clases.

Los modelos comparados son Logistic Regression, SVM RBF, Random Forest,
Extra Trees, HistGradientBoosting y XGBoost.

Los artefactos finales se guardan en `notebooks_workflow/modelos/`:

```text
plank_model.joblib
plank_metadata.json
hollow_body_model.joblib
hollow_body_metadata.json
```

La metadata conserva el orden exacto de las características, el algoritmo,
los hiperparámetros, las métricas de validación, los participantes y si la
selección es provisional. La notebook de cámara carga estos mismos artefactos.


## 5. Metodología de entrenamiento y validación

Se comparan seis algoritmos: Logistic Regression, SVM RBF, Random Forest, Extra
Trees, HistGradientBoosting y XGBoost. Las transformaciones están dentro de un
`sklearn.pipeline.Pipeline`: imputación por mediana para todos los modelos y
`StandardScaler` para Logistic Regression y SVM; los modelos de árboles no se
escalan. XGBoost adapta internamente las etiquetas binarias a enteros y devuelve
las etiquetas originales.

La validación usa `StratifiedGroupKFold` agrupado por `participant_id`: cinco
folds externos y hasta tres folds internos. Las ventanas de un participante
permanecen juntas en train o validación, evitando que el mismo sujeto aparezca
en ambos conjuntos. El código comprueba explícitamente el solapamiento de
participantes en los folds. Se comparan inicialmente todos los candidatos con
los mismos folds; los dos mejor posicionados pasan a tuning anidado. La
selección prioriza F1 macro y, como desempate, recall `incorrect`, Balanced
Accuracy y menor desviación estándar entre folds.

La imputación ocurre dentro de cada fold para evitar ajustar el preprocesamiento
con información de validación. La notebook realiza la comparación inicial
agrupada y muestra la comparación anidada de los dos finalistas. También
calcula la matriz de confusión y accuracy, precision, recall y F1 del ganador
usando las predicciones OOF agregadas. Estas métricas agregadas pueden diferir
de la media de métricas calculadas fold por fold.

## 6. Resultados experimentales y selección de modelos

Los resultados cambian cuando se actualiza Gold y se vuelve a entrenar. La
última ejecución registrada seleccionó SVM RBF para ambos ejercicios:

| Ejercicio | Modelo y parámetros | Ventanas | Participantes | F1 macro outer OOF (media ± SD) | Recall `incorrect` (media ± SD) |
|---|---|---:|---:|---:|---:|
| Plank | SVM RBF (`C=5.0`, `gamma=0.01`, sin pesos de clase) | 56 | 12 | 0.805 ± 0.160 | 0.669 ± 0.285 |
| Hollow Body Hold | SVM RBF (`C=0.5`, `gamma=scale`, pesos balanceados) | 78 | 9 | 0.801 ± 0.268 | 0.895 ± 0.174 |

La notebook de entrenamiento presenta una matriz de confusión y métricas
clásicas para cada ganador, calculadas con sus predicciones OOF agregadas.
Filas de la matriz = clase real; columnas = clase predicha:

| Ejercicio | Real / predicho | `correct` | `incorrect` |
|---|---|---:|---:|
| Plank | `correct` | 21 | 0 |
| Plank | `incorrect` | 10 | 25 |
| Hollow Body Hold | `correct` | 26 | 7 |
| Hollow Body Hold | `incorrect` | 5 | 40 |

Las métricas clásicas sobre las mismas predicciones OOF agregadas son:

| Ejercicio | Accuracy | Precision `incorrect` | Recall `incorrect` | F1 `incorrect` | F1 macro |
|---|---:|---:|---:|---:|---:|
| Plank | 0.821 | 1.000 | 0.714 | 0.833 | 0.821 |
| Hollow Body Hold | 0.846 | 0.851 | 0.889 | 0.870 | 0.841 |

La selección se marca provisional si hay menos de 12 participantes o si algún
participante aparece con una sola clase. En esta ejecución Plank tiene cinco
participantes con una sola clase y Hollow Body Hold tiene nueve participantes,
cinco de ellos con una sola clase. Las matrices y métricas se recalculan al
ejecutar [`2_Entrenamiento.ipynb`](notebooks_workflow/2_Entrenamiento.ipynb);
no representan una validación clínica ni garantizan generalización a nuevas
poblaciones.

## 7. Guía de ejecución

Ejecuta `notebooks_workflow/2_Entrenamiento.ipynb` desde la raíz del proyecto
después de generar los Parquet Gold. Compara los seis algoritmos, selecciona un
ganador por ejercicio y guarda sus archivos `*_model.joblib` y
`*_metadata.json` en `notebooks_workflow/modelos/`. Al final muestra la
comparación anidada, la matriz de confusión OOF y las métricas clásicas finales
de cada ganador.

Para regenerar Bronze → Silver → Gold se necesitan los videos originales,
ausentes de Git. La fase `all` ejecuta preparación, landmarks y features. En
esta copia ya existen Parquet Silver/Gold, por lo que un reprocesamiento requiere
`--overwrite`; la extracción de frames completa se conserva:

```powershell
python -m src.pipeline --exercise plank --phase all --overwrite
python -m src.pipeline --exercise hollow_body --phase all --overwrite
```

Las imágenes de frames se generan a 7 FPS; las ventanas Gold usan los valores
documentados en la sección 4. `python -m src.pipeline --help` muestra opciones
para ejecutar cada fase por separado.

Para inferencia, ejecuta `notebooks_workflow/3_Camara.ipynb` y selecciona
`plank` o `hollow_body` en la variable `EXERCISE`. Cada ejecución carga un solo
modelo desde `notebooks_workflow/modelos/`. La ventana muestra si la pose fue
detectada, el estado de calidad y la etiqueta predicha. Se requiere una pose
completa y características válidas: visibility y presence usan umbral **0.5**
cuando el campo está disponible; si un valor requerido falta o la ventana no
alcanza el mínimo por característica, no se emite una predicción. El buffer en
vivo contiene 2 segundos a 5 FPS (10 muestras) y exige al menos 5 muestras
válidas por característica. La etiqueta se estabiliza por voto mayoritario de
hasta las últimas 5 predicciones; ese historial se borra al perder la pose o la
calidad. Presiona **Q** para cerrar la aplicación. La interfaz marca como
experimental el modelo cuya metadata indica una selección provisional y no
presenta porcentajes de confianza.

## 8. Pruebas y validación del sistema

Ejecuta la suite con `unittest` (no se requiere instalar pytest):

```powershell
python -m unittest discover -s tests -v
```

La última ejecución verificada terminó con **24 pruebas aprobadas**. Los tests
cubren cálculos geométricos, validación de características, ventanas sin mezcla
de etiquetas, entrada de video/metadata, buffer temporal, estabilización de
predicciones, ciclo de vida de la cámara, compatibilidad del candidato XGBoost
y carga/predicción con los artefactos finales.

La notebook de entrenamiento verifica que no haya participantes compartidos
entre train y validación, y guarda el orden de características en la metadata
para que la notebook de cámara entregue las mismas columnas al modelo.

Los comandos de ayuda del pipeline y de ambos evaluadores fueron ejecutados
durante la revisión. El CLI de cámara se validó sin iniciar captura; no se
dispuso de una cámara física para probar inferencia visual de extremo a extremo.

## 9. Limitaciones conocidas y trabajo futuro

* El tamaño muestral es reducido: 12 participantes Plank y 9 Hollow Body.
  Cinco participantes de cada ejercicio aparecen con una sola clase; la
  variabilidad entre folds es alta y la selección se marca provisional.
* Las vistas de cámara y condiciones de captura son limitadas. La posición,
  iluminación, oclusiones y visibilidad pueden impedir la extracción o
  degradar las características.
* `error_type` no tiene anotaciones disponibles; el modelo no ofrece
  diagnóstico granular ni retroalimentación causal. La detección de pose no
  mide contacto lumbar con el suelo.
* La reconstrucción de timestamps asume videos CFR. El SVM RBF no ofrece
  importancia nativa por característica y las importancias impurity-based del
  Random Forest pueden estar sesgadas; ninguna debe interpretarse causalmente.
* No se han calibrado probabilidades ni se ha probado el rendimiento en una
  cámara física en este entregable. Los resultados son experimentales y no
  deben utilizarse como evaluación clínica.

El Entregable 2 puede ampliar el dataset con más participantes y anotaciones
consistentes, agregar clasificación multiclase de tipos de error, diseñar
retroalimentación biomecánica específica y medir/optimizar latencia en las
condiciones reales de uso.
