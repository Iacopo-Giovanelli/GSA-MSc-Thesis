from pathlib import Path
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 14 17:05:48 2024

@author: stevo
"""

# %%

import calliope
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

# â”€â”€ SOLVE â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
try:
    calliope.set_log_level("Error")
except:
    calliope.set_log_verbosity("Error")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_FILE = PROJECT_ROOT / "model" / "model.yaml"
model = calliope.Model(str(MODEL_FILE), scenario="PNIEC_NUC_2050")
model.run()

# â”€â”€ EXPORT CSV â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
RESULTS_DIR = PROJECT_ROOT / "results" / "nominal" / "NUC_2050"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
model.to_csv(RESULTS_DIR)

# â”€â”€ AGGREGA PRODUZIONE â†’ output.xlsx â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
 # â† se tieni calc_lcoe.py separato
  # %%


