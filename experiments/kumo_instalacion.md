# Fase 4 · Kumo Forecast (NVIDIA) en el PC Linux con RTX 5060

Kumo Forecast (antes NV-Tesseract Forecasting) se añadió **al final** de la comparativa, después de los
modelos preentrenados. Es el encoder MOMENT-1-large congelado más una cabeza de previsión que se entrena
con nuestros datos. Código: `experiments/zoo/kumo.py` y `experiments/kumo_runs.py`.

Versiones comprobadas el 20-12-2026 en las fuentes oficiales (enlaces al final). Revísalas si pasa tiempo.

## 0. Lo que hay que saber antes

- **RTX 5060 = Blackwell, capacidad de cómputo 12.0 (sm_120)** (tabla de NVIDIA). Necesita PyTorch
  compilado con CUDA 12.8 o posterior. Las versiones de PyTorch con CUDA 12.1-12.6 no tienen kernels para
  sm_120 y fallan con «no kernel image is available».
- **Kumo no lista Blackwell entre sus arquitecturas probadas** (su ficha menciona Ampere y Hopper,
  A100/H100). Debería funcionar con PyTorch para sm_120, pero no está garantizado: por eso el primer paso
  es `prueba`.
- Con los wheels de PyTorch **no hace falta instalar el CUDA Toolkit**: traen sus propias bibliotecas de
  CUDA. Solo hace falta el **driver** de NVIDIA, con versión suficiente para la CUDA del wheel.
- Kumo-Forecast **no está en PyPI**: se instala desde su repositorio. Su `pyproject.toml` pide
  Python ≥ 3.10 y torch ≥ 2.7.0 (el README de Kumo-TS usa 3.12 con `uv sync`; aquí usamos `pip install -e .`
  con 3.11, el mismo Python que el resto del proyecto).
- Licencia de Kumo: Apache-2.0 (código y pesos, según el repositorio y la ficha de Hugging Face).

## 1. Driver de NVIDIA

Driver mínimo para Linux según las notas de versión de CUDA:

| CUDA del wheel de PyTorch | Driver mínimo (Linux) |
|---|---|
| 12.8 (`cu128`) | ≥ 570.26 (12.8 GA); ≥ 570.124.06 (12.8 Update 1) |
| 12.9 (`cu129`) | ≥ 575.51.03 |
| 13.x (`cu130`, `cu132`, `cu134`) | ≥ 580 (compatibilidad de versión menor de 13.x; rama recomendada: R580 para 13.0, R595 para 13.2, R615 para 13.4) |

```bash
nvidia-smi                       # versión del driver y «CUDA Version» máxima que admite
# Ubuntu: instalar el driver recomendado (propietario o «open»; para Blackwell, NVIDIA usa los módulos «open»)
sudo ubuntu-drivers list
sudo ubuntu-drivers install      # o: sudo apt install nvidia-driver-<versión>-open
sudo reboot
nvidia-smi                       # comprobar de nuevo
```

## 2. Entorno de Python 3.11

```bash
conda create -n retail-kumo python=3.11 -y      # o: uv venv --python 3.11 .venv-kumo
conda activate retail-kumo
```

## 3. PyTorch con CUDA para Blackwell

Elegir según la «CUDA Version» que muestre `nvidia-smi` (versiones que existen en el índice oficial de
PyTorch para Python 3.11 en Linux x86_64):

```bash
# Driver ≥ 595 (CUDA 13.2 o superior en nvidia-smi): la última versión de PyTorch
pip install "torch==2.16.0" --index-url https://download.pytorch.org/whl/cu132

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
python experiments/kumo_runs.py prueba       # instalación, GPU y tiempos con 2 semanas de pedido
python experiments/kumo_runs.py comprobar    # dos entrenamientos con la misma semilla → ¿iguales?
python experiments/kumo_runs.py congelado    # cabeza entrenada una vez (datos anteriores al 02-01-2023)
python experiments/kumo_runs.py sistema      # cabeza reentrenada al empezar cada uno de los 17 lotes
```

Después, copiar `experiments/cache/phase4/` al Mac. El análisis (método de agregación por calibración,
percentil de validación y costes por lote) lo hace el cuaderno 05 con las mismas funciones que los
clásicos.

Si `prueba` falla con «no kernel image» o «sm_120 is not compatible», el PyTorch instalado no tiene
kernels para Blackwell: revisar el paso 3. Si Kumo falla por algo propio de la arquitectura, ejecutar
en CPU (`KumoConfig(device="cpu")`) solo para comprobar el resto del código, y anotarlo.

## Fuentes oficiales

- Índice de wheels de PyTorch (versiones por variante de CUDA): https://download.pytorch.org/whl/cu132/torch/ y https://download.pytorch.org/whl/cu128/torch/
- Drivers mínimos por versión de CUDA: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
- Capacidad de cómputo de la GeForce RTX 5060 (12.0): https://developer.nvidia.com/cuda-gpus
- Kumo Forecast: https://huggingface.co/nvidia/Kumo-Forecast y https://github.com/NVIDIA/Kumo-TS (carpeta Kumo-Forecast)
