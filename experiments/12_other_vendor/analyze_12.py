"""Exp. 12: H1-H4 para Qwen con el mismo código y los mismos rivales que el exp. 11 (analyze_11.py).
  python3 analyze_12.py   -> imprime las tablas y escribe analysis.json en esta carpeta"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "11_generality"))
import analyze_11 as A                                                # noqa: E402
A.HERE = HERE; A.LLMS = ["llm_qwen"]
if __name__ == "__main__":
    A.main()
