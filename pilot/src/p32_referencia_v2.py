"""Referencia vigente de p32 desde 2026-12-24: capitalización de p44 y fundamentales reparados de p53.
p32_referencia.py se conserva sin cambios para reproducir p45-p52. Uso: segmentos() -> [(tramo, panel, A, PX, sector, fechas)]."""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import p32_multitema  # noqa: E402,F401


def segmentos():
    return pickle.loads((ROOT / "data" / "processed" / "p53" / "segmentos.pkl").read_bytes())
