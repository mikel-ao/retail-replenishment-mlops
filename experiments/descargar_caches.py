"""Descarga las cachés del artículo (release paper-v1) y las descomprime en experiments/cache/.

    python experiments/descargar_caches.py                  # descarga desde GitHub
    python experiments/descargar_caches.py --file X.tar.gz  # usa un archivo ya descargado

Son las previsiones y resultados que leen experiments/nb05_comparativa.py y experiments/figuras_comparativa.py
(fases 1 y 2, ejecuciones de producción con 10 semillas, registro y versiones del Mac); phase4/ (Kumo) ya está
versionado en el repositorio. Con ellas el cuaderno 05 y las figuras se regeneran sin reentrenar. La suma SHA256
se comprueba antes de descomprimir.
"""
import argparse
import hashlib
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

NAME = "vn2-paper-v1-cache.tar.gz"
URL = f"https://github.com/mikel-ao/retail-replenishment-mlops/releases/download/paper-v1/{NAME}"
SHA256 = "0ed2c270d73fa6d15fbf26cee604a44b55106dacf5e114b6e5ab101b3204b7f5"
EXPERIMENTS = Path(__file__).resolve().parent  # el archivo contiene cache/...


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", type=Path, help="archivo ya descargado (si no, se descarga de GitHub)")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = args.file
        if path is None:
            path = Path(tmp) / NAME
            print(f"Descargando {URL}")
            urllib.request.urlretrieve(URL, path)
        digest = sha256(path)
        if digest != SHA256:
            sys.exit(f"SHA256 incorrecta: {digest} (se esperaba {SHA256})")
        print("SHA256 correcta")
        with tarfile.open(path, "r:gz") as tar:
            members = tar.getmembers()
            if any(not m.name.startswith("cache/") for m in members):
                sys.exit("El archivo contiene rutas fuera de cache/")
            tar.extractall(EXPERIMENTS, filter="data")
    print(f"{len(members)} ficheros en {EXPERIMENTS / 'cache'}")


if __name__ == "__main__":
    main()
