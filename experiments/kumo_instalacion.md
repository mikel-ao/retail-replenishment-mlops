# Fase 4 · Kumo Forecast (NVIDIA) en el PC Linux con RTX 5060

Kumo Forecast (antes NV-Tesseract Forecasting) se añadió **al final** de la comparativa, después de los
modelos preentrenados. Es el encoder MOMENT-1-large congelado más una cabeza de previsión que se entrena
con nuestros datos. Código: `experiments/zoo/kumo.py`, `experiments/kumo_runs.py` y
`experiments/kumo_mascara.py`.

Versiones comprobadas el 20-12-2026 en las fuentes oficiales (enlaces al final). Revísalas si pasa tiempo.
Todos los comandos son de Linux (bash); no hay pasos de Windows.

## Paso 0. Comprobar el driver que ya hay (antes de instalar nada)

```bash
nvidia-smi
```

- **Si funciona y la versión del driver es de la serie 570 o posterior: no actualizar el driver.** Ir al
  paso 2 y elegir PyTorch en la tabla del paso 3 según esa versión (570-579 → `cu128`; 580-594 → `cu130`;
  595 o posterior → `cu132`).
- Solo si `nvidia-smi` no funciona o el driver es anterior a la serie 570, seguir el paso 1.

## Supuestos (comprobar en el PC antes de empezar)

| | Supuesto | Cómo comprobarlo |
|---|---|---|
| Sistema | **Ubuntu 24.04 LTS**, x86_64 | `lsb_release -a` y `uname -m` |
| Driver | **Serie 595 o posterior, módulos de kernel «open»** (paquete `nvidia-driver-595-open` o superior) | `nvidia-smi` (versión del driver y «CUDA Version») y `cat /proc/driver/nvidia/version` (tiene que decir «Open Kernel Module») |
| GPU | GeForce RTX 5060, capacidad de cómputo 12.0 | `nvidia-smi --query-gpu=name,compute_cap --format=csv` |
| Python | 3.11 (conda o uv) | `python --version` |

Si la distribución no es Ubuntu, el paso 1 cambia (gestor de paquetes y nombre del paquete del driver);
el resto es igual. Con un driver de la serie 570-594 no hace falta actualizar: el paso 3 indica qué
PyTorch usar.

## 0. Lo que hay que saber antes

- **RTX 5060 = Blackwell, capacidad de cómputo 12.0 (sm_120)** (tabla de NVIDIA). Necesita PyTorch
  compilado con CUDA 12.8 o posterior. Las versiones de PyTorch con CUDA 12.1-12.6 no tienen kernels para
  sm_120 y fallan con «no kernel image is available».
- **En Linux, Blackwell solo funciona con los módulos de kernel «open» de NVIDIA**; los propietarios no lo
  admiten (README del driver de NVIDIA).
- **Kumo no lista Blackwell entre sus arquitecturas probadas** (su ficha menciona Ampere y Hopper,
  A100/H100). Debería funcionar con PyTorch para sm_120, pero no está garantizado: por eso el primer paso
  es `prueba`.
- Con los wheels de PyTorch **no hace falta instalar el CUDA Toolkit**: traen sus propias bibliotecas de
  CUDA. Solo hace falta el **driver** de NVIDIA, con versión suficiente para la CUDA del wheel.
- Kumo-Forecast **no está en PyPI**: se instala desde su repositorio. Su `pyproject.toml` pide
  Python ≥ 3.10 y torch ≥ 2.7.0 (el README de Kumo-TS usa 3.12 con `uv sync`; aquí usamos `pip install -e .`
  con 3.11, el mismo Python que el resto del proyecto).
- Licencia de Kumo: Apache-2.0 (código y pesos, según el repositorio y la ficha de Hugging Face).

## 1. Driver de NVIDIA (módulos «open»): solo si el paso 0 lo pide

Driver mínimo para Linux según las notas de versión de CUDA:

| CUDA del wheel de PyTorch | Driver mínimo (Linux) |
|---|---|
| 12.8 (`cu128`) | ≥ 570.26 (12.8 GA); ≥ 570.124.06 (12.8 Update 1) |
| 12.9 (`cu129`) | ≥ 575.51.03 |
| 13.x (`cu130`, `cu132`, `cu134`) | ≥ 580 (compatibilidad de versión menor de 13.x; rama de referencia: R580 para 13.0, R595 para 13.2, R615 para 13.4) |

```bash
nvidia-smi                                  # versión del driver y «CUDA Version» máxima que admite
cat /proc/driver/nvidia/version             # tiene que decir «Open Kernel Module»
# Si falta o es antiguo (Ubuntu): ver los drivers disponibles e instalar uno «-open» de la serie 595 o posterior
sudo ubuntu-drivers list
sudo apt install nvidia-driver-595-open     # o la serie «-open» más reciente que ofrezca ubuntu-drivers
sudo reboot
nvidia-smi
```

## 2. Entorno de Python 3.11

```bash
conda create -n retail-kumo python=3.11 -y      # o: uv venv --python 3.11 .venv-kumo
conda activate retail-kumo
```

## 3. PyTorch con CUDA para Blackwell

Elegir según el driver que muestre `nvidia-smi` (versiones que existen en el índice oficial de PyTorch
para Python 3.11 en Linux x86_64):

```bash
# Driver ≥ 595 (supuesto; CUDA 13.2 o superior en nvidia-smi): la última versión de PyTorch
pip install "torch==2.16.0" --index-url https://download.pytorch.org/whl/cu132

# Driver 580-594 (CUDA 13.0-13.1): la última versión de PyTorch con wheels cu130
pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu130

# Driver 570-579 (CUDA 12.8-12.9): la última versión de PyTorch con wheels cu128
pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
```

Comprobación (tiene que decir `(12, 0)` y `sm_120` en la lista de arquitecturas):

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), \
torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.get_arch_list())"
```

## 4. Kumo-Forecast

```bash
mkdir -p ~/src && cd ~/src
git clone https://github.com/NVIDIA/Kumo-TS.git
cd Kumo-TS/Kumo-Forecast
pip install -e .                 # kumo-forecast 1.0.1; no reinstala torch si ya cumple torch>=2.7.0
export KUMO_DIR=~/src/Kumo-TS/Kumo-Forecast
```

Los pesos de MOMENT-1-large (AutonLab) se descargan de Hugging Face la primera vez (~1,4 GB).

## 5. Este repositorio

```bash
git clone <este repositorio> && cd retail-replenishment-mlops
git checkout comparativa-modelos
pip install -r requirements-kumo.txt     # resto de dependencias (pandas < 3, mlflow, prophet…)
# Copiar los datos de VN2 a data/raw/vn2 (los mismos ficheros que en el Mac)
```

## 6. Ejecución (en este orden)

```bash
python experiments/kumo_runs.py prueba       # 1. instalación, GPU y tiempos con 2 semanas de pedido
python experiments/kumo_mascara.py           # 2. ¿tiene efecto la máscara? (20 series con roturas)
python experiments/kumo_runs.py comprobar    # 3. dos entrenamientos con la misma semilla → ¿iguales?
python experiments/kumo_runs.py congelado    # 4. cabeza entrenada una vez (datos anteriores al 02-01-2023)
python experiments/kumo_runs.py sistema      # 5. cabeza reentrenada al empezar cada uno de los 17 lotes
```

### Las roturas de stock: NaN con máscara (decidido antes de ejecutar en el PC)

**Decisión, tomada a priori (21-12-2026), antes de ejecutar nada en el PC:** las semanas sin stock se
pasan a Kumo como **NaN con `input_mask = 0`**, al entrenar la cabeza y al predecir (las dos usan
`kumo.windows`). Es una **desviación del uso de serie de Kumo**, que rellena los nulos con ceros (su
alternativa para datos con huecos, `handle_missingness=True`, carga otro checkpoint, incompatible con
entrenar nuestra cabeza). El motivo es el código de MOMENT en Kumo-Forecast (`backbone.py`, `forecast()`):

- **Normalización (RevIN):** la media y la desviación de cada serie se calculan solo con los puntos con
  máscara 1, así que los huecos quedan fuera, igual que el relleno inicial.
- **Valores:** después se normalizan *todos* los puntos y los NaN pasan a 0, es decir, a la media de la
  serie. Un hueco pasado como 0 entraría como −media/desviación, que equivale a demanda cero en la rotura:
  justo lo que se quiere evitar. El embedding de los parches no usa la máscara al prever.
- **Atención por parches:** el encoder trabaja con parches de 8 semanas y un parche solo entra en la
  atención si sus 8 puntos tienen máscara 1. Un parche con **algún** hueco queda fuera de la atención
  entero; aun así **su salida del encoder llega a la cabeza**, que aplana todos los parches.

**Paso 2 (`kumo_mascara.py`) solo comprueba que la máscara tiene efecto; no elige variante.** Con la misma
cabeza y semilla, en las 20 series con más roturas, compara la variante principal (NaN con máscara 0) con
dos comprobaciones: 0 con máscara 0 y relleno a ceros (0 con máscara 1, como Kumo de serie). **Se detiene
con error si la principal y el relleno a ceros dan previsiones idénticas**: en ese caso no hay que lanzar
los pasos 4 y 5. Las comprobaciones nunca se usan para elegir cómo pasar las roturas.

En la ejecución completa (pasos 4 y 5), `kumo_<variante>_mascara.csv` registra el porcentaje de puntos
enmascarados (huecos sobre los puntos con historia, relleno inicial, parches con algún hueco y total).

**Ventanas que pueden dar NaN.** Una ventana sin ningún dato (la primera semana de venta de cada serie:
la media de RevIN sería NaN) o sin ningún parche de 8 semanas completo (la atención quedaría entera
enmascarada) no se usa para entrenar la cabeza; al predecir, esas filas y cualquier previsión no finita
llevan la previsión del benchmark de VN2 como respaldo. Con los datos reales (contado sin modelo): al
predecir son 72 ventanas sin datos y 1.162 sin parche completo, el 2,0 % de las 63.170 filas; al
entrenar la última cabeza se descartan 3.380 de 78.852 ventanas. `kumo_<variante>_respaldo.csv` guarda
los recuentos de cada tramo y la tabla de previsiones marca cada fila en la columna `fuente`.

**Regla decidida a priori (21-12-2026), antes de ejecutar nada en el PC, para las ventanas sin ningún
parche completo:**

1. En el PC, antes de los pasos 4 y 5, comprobar si esas ventanas dan previsiones finitas con el modelo
   cargado (encoder congelado y cabeza recién creada): pasar por el modelo todas las ventanas sin ningún
   parche completo (las 1.162 de predicción y las de entrenamiento) y contar las previsiones no finitas.
2. **Si todas son finitas:** incluirlas al entrenar la cabeza y al predecir. El respaldo del benchmark
   queda solo para las ventanas con la máscara entera a 0 (sin ningún dato) y para cualquier previsión
   no finita.
3. **Si alguna no es finita:** mantener la exclusión actual (fuera del entrenamiento y con el respaldo del
   benchmark al predecir).

La decisión se toma solo con ese recuento de finitud, nunca mirando costes ni previsiones. Se anota el
resultado (número de ventanas comprobadas y de no finitas) junto a los resultados de Kumo.

**Nota (diagnóstico de los demás modelos, sin recalcular costes).** El simulador pone `S = 0` (y por tanto
pedido 0) en las filas sin previsión. En los otros modelos del zoo son muy pocas: Croston SBA, TSB, ETS,
estacional ingenua, Chronos-2 (con y sin covariables), TiRex y TimesFM 2.5 dejan sin previsión 2 de las
40.128 filas de los lotes (la primera semana de venta de 2 series, sin ningún dato previo) y 13 filas de
las semanas de validación de 2022. El híbrido no deja ninguna en los lotes. El benchmark, por diseño, no
deja filas sin previsión: sin datos en las 13 semanas anteriores su nivel es 0 (42 filas de los lotes,
entre ellas esas 2), así que en esas 2 filas pide lo mismo que los modelos que no tienen previsión.

Después, copiar `experiments/cache/phase4/` al Mac. El análisis (método de agregación por calibración,
percentil de validación y costes por lote) lo hace el cuaderno 05 con las mismas funciones que los
clásicos.

Si `prueba` falla con «no kernel image» o «sm_120 is not compatible», el PyTorch instalado no tiene
kernels para Blackwell: revisar los pasos 1 y 3. Si Kumo falla por algo propio de la arquitectura,
ejecutar en CPU (`KumoConfig(device="cpu")`) solo para comprobar el resto del código, y anotarlo.

## Fuentes oficiales

- Índice de wheels de PyTorch (versiones por variante de CUDA): https://download.pytorch.org/whl/cu132/torch/, https://download.pytorch.org/whl/cu130/torch/ y https://download.pytorch.org/whl/cu128/torch/
- Drivers mínimos por versión de CUDA: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
- Blackwell solo con módulos de kernel «open» (README del driver 595.84): https://download.nvidia.com/XFree86/Linux-x86_64/595.84/README/kernel_open.html
- Capacidad de cómputo de la GeForce RTX 5060 (12.0): https://developer.nvidia.com/cuda-gpus
- Kumo Forecast: https://huggingface.co/nvidia/Kumo-Forecast y https://github.com/NVIDIA/Kumo-TS (carpeta Kumo-Forecast)
