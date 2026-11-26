#!/usr/bin/env python3
"""
scripts/generate_supplementary_tables.py
Delegates cleanly to scripts/generate_tables_and_macros.py (SSOT) so main and supplementary tables share one single implementation.
"""
from generate_tables_and_macros import main

if __name__ == "__main__":
    main()
