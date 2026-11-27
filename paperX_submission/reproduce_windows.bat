@echo off
python -m pip install -r code\requirements.txt
python code\run_all.py
python code\make_figures.py
python code\validate_results.py
pdflatex -interaction=nonstopmode manuscript.tex
pdflatex -interaction=nonstopmode manuscript.tex
