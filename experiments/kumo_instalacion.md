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
python experiments/kumo_runs.py prueba                           # 1. instalación, GPU y tiempos
python experiments/kumo_mascara.py                               # 2. ¿tiene efecto la máscara?
python experiments/kumo_runs.py parches                          # 3. ventanas sin parche completo: ¿finitas?
python experiments/kumo_runs.py comprobar --incluir-sin-parche   # 4. dos entrenamientos → ¿iguales?
python experiments/kumo_runs.py congelado --incluir-sin-parche   # 5. cabeza entrenada una vez
python experiments/kumo_runs.py sistema --incluir-sin-parche     # 6. cabeza reentrenada en cada lote
```

La lista completa de comandos, del paso 0 al final, está en la última sección.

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
los pasos 5 y 6. Las comprobaciones nunca se usan para elegir cómo pasar las roturas.

En la ejecución completa (pasos 5 y 6), `kumo_<variante>_mascara.csv` registra el porcentaje de puntos
enmascarados (huecos sobre los puntos con historia, relleno inicial, parches con algún hueco y total).

**Ventanas que pueden dar NaN.** Hay dos tipos:

- **Sin ningún dato** (máscara entera a 0): la primera semana de venta de cada serie. La media de RevIN
  sería NaN. Nunca se usan: al entrenar se descartan y al predecir llevan la previsión del benchmark de
  VN2 como respaldo.
- **Sin ningún parche de 8 semanas completo:** la atención del encoder quedaría entera enmascarada; que eso
  dé NaN depende de la implementación de la atención y no se puede saber sin ejecutar el modelo.

Con los datos reales (contado sin modelo): al predecir hay 72 ventanas sin datos y 1.162 sin parche
completo, de 63.170 filas; al entrenar la cabeza del último lote, 3.380 de 78.852 ventanas no tienen
parche completo.

**Regla decidida a priori (21-12-2026, revisada el mismo día, antes de ejecutar nada en el PC), ventana a
ventana, para las que no tienen ningún parche completo** (opción `--incluir-sin-parche`):

1. **Al entrenar:** cada ventana sin parche completo se incluye si el modelo (encoder congelado y cabeza
   sin entrenar) da para ella una previsión finita, y se excluye si no.
2. **Al predecir:** se incluyen todas; las que den una previsión no finita llevan el respaldo del benchmark.
3. El respaldo del benchmark queda, por tanto, solo para las ventanas sin ningún dato y para las
   previsiones no finitas.
4. **Paso 3 (`parches`)** cuenta, antes de entrenar, cuántas ventanas hay de cada tipo (sin datos, con
   algún parche completo, sin parche completo finitas y sin parche completo no finitas), al entrenar y al
   predecir, y lo guarda en `kumo_parches.csv`. Los pasos 5 y 6 vuelven a contarlo en cada entrenamiento
   (`kumo_<variante>_entrenamientos.csv`) y en cada tramo de previsión (`kumo_<variante>_respaldo.csv`,
   más la columna `fuente` de cada fila).

La regla no depende de costes ni de previsiones: solo de si cada previsión es finita. Los recuentos se
anotan junto a los resultados de Kumo. Sin la opción `--incluir-sin-parche`, el código mantiene la
exclusión prudente (todas fuera del entrenamiento y con respaldo al predecir); no se usa en la comparativa.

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

## Lista de comandos, en orden (del paso 0 al final)

Los únicos valores que hay que sustituir son `<usuario>@<pc>` (acceso SSH al PC desde el Mac) y la serie
del driver en el paso 0.

**En el Mac, antes de empezar**

```bash
cd ~/repos/retail-replenishment-mlops
git push -u origin comparativa-modelos                       # la rama aún no está en GitHub
scp -r data/raw/vn2 <usuario>@<pc>:~/vn2-datos               # datos de VN2 (4 MB; no están en git)
```

**En el PC (Linux, bash)**

```bash
# Paso 0: driver que ya hay. Si funciona y la serie es 570 o posterior, NO actualizar el driver.
nvidia-smi
cat /proc/driver/nvidia/version                              # tiene que decir «Open Kernel Module»
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
lsb_release -a && uname -m                                   # supuesto: Ubuntu 24.04 LTS, x86_64
# Solo si nvidia-smi falla o el driver es anterior a 570 (paso 1):
#   sudo ubuntu-drivers list && sudo apt install nvidia-driver-595-open && sudo reboot

# Paso 2: entorno de Python 3.11
conda create -n retail-kumo python=3.11 -y
conda activate retail-kumo

# Paso 3: PyTorch según la serie del driver (UNA de las tres líneas)
pip install "torch==2.16.0" --index-url https://download.pytorch.org/whl/cu132   # driver 595 o posterior
# pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu130 # driver 580-594
# pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128 # driver 570-579
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), \
torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.get_arch_list())"
# Tiene que decir True, (12, 0) y sm_120 en la lista

# Paso 4: Kumo-Forecast
mkdir -p ~/src && cd ~/src
git clone https://github.com/NVIDIA/Kumo-TS.git
cd ~/src/Kumo-TS/Kumo-Forecast && pip install -e .
export KUMO_DIR=~/src/Kumo-TS/Kumo-Forecast

# Paso 5: este repositorio y los datos
cd ~/src
git clone https://github.com/mikel-ao/retail-replenishment-mlops.git
cd ~/src/retail-replenishment-mlops
git checkout comparativa-modelos
pip install -r requirements-kumo.txt
mkdir -p data/raw && cp -r ~/vn2-datos data/raw/vn2
python -m pytest -q tests/test_zoo_protocol.py               # tests del protocolo y de Kumo (sin modelo)

# Paso 6: ejecución, en este orden (cada paso, solo si el anterior ha ido bien)
python experiments/kumo_runs.py prueba                           # 1. instalación, GPU y tiempos
python experiments/kumo_mascara.py                               # 2. la máscara tiene efecto (si no: PARAR)
python experiments/kumo_runs.py parches                          # 3. recuento por tipo de ventana
python experiments/kumo_runs.py comprobar --incluir-sin-parche   # 4. dos entrenamientos → ¿iguales?
python experiments/kumo_runs.py congelado --incluir-sin-parche   # 5. cabeza entrenada una vez
python experiments/kumo_runs.py sistema --incluir-sin-parche     # 6. cabeza reentrenada en cada lote

# Al terminar: resultados al Mac
scp -r experiments/cache/phase4 <usuario>@<mac>:~/repos/retail-replenishment-mlops/experiments/cache/
```

Qué mirar en cada paso: `prueba` imprime el entorno (tiene que salir la RTX 5060 con capacidad `(12, 0)`)
y los tiempos; `kumo_mascara.py` termina con error si la máscara no tiene efecto; `parches` deja
`kumo_parches.csv`; `comprobar` tiene que dar `máx. |Δ| = 0` (si no, anotarlo: el entrenamiento en GPU no
sería determinista); `congelado` y `sistema` dejan las previsiones, los entrenamientos, la máscara y el
respaldo en `experiments/cache/phase4/`. Cada paso de `kumo_runs.py` guarda además `kumo_<paso>_entorno.json` con el
commit de Kumo-TS (`git -C $KUMO_DIR rev-parse HEAD`), si tenía cambios sin confirmar, el commit de este
repositorio y las versiones de Python, torch, CUDA, cuDNN y driver; si `KUMO_DIR` no está definido o no es
un repositorio git, para con error antes de cargar datos (clonar Kumo-TS con `git clone`, no descargar el
zip).
