"""
Script de inicio del servidor FastAPI del pipeline DEVIOZ.

Uso:
    python start_pipeline.py

El servidor arranca en http://localhost:5000
Documentación interactiva: http://localhost:5000/docs
"""
import os
import subprocess
import sys
from pathlib import Path

# Fix Windows emoji/UTF-8 encoding issues with CrewAI verbose output
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

PROJECT_DIR = Path(__file__).parent

DEV_MODE = "--dev" in sys.argv or "--reload" in sys.argv

print("=" * 60)
print("  DEVIOZ — Document Intelligence Pipeline")
print("  FastAPI server en http://localhost:5000")
print("  Docs: http://localhost:5000/docs")
print(f"  Modo: {'DESARROLLO (--reload)' if DEV_MODE else 'PRODUCCIÓN LOCAL (2 workers)'}")
print("=" * 60)
print()

if DEV_MODE:
    cmd = [
        sys.executable, "-m", "uvicorn",
        "main:app",
        "--host", "0.0.0.0",
        "--port", "5000",
        "--reload",
        "--reload-dir", str(PROJECT_DIR),
        "--reload-dir", str(PROJECT_DIR / "src"),
    ]
else:
    # 2 workers paralelos: procesa 2 PDFs simultáneamente sin bloquearse
    cmd = [
        sys.executable, "-m", "uvicorn",
        "main:app",
        "--host", "0.0.0.0",
        "--port", "5000",
        "--workers", "2",
        "--log-level", "info",
    ]

subprocess.run(cmd, cwd=str(PROJECT_DIR))
