"""Seed the SQLite database with structured financial statement data matching the annual reports.

All monetary values are in USD millions unless noted otherwise.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "financials.db"

COMPANIES = [
    ("MRDP", "Meridian Payments Inc.", "Fintech / Digital Payments", "NYSE", "Elena Vance"),
    ("ARCS", "Aurora Cloud Systems Inc.", "Cloud & AI Infrastructure", "NASDAQ", "Marcus Chen"),
    ("HLGE", "Helios Grid Energy Corp.", "Renewable Energy & Storage", "NYSE", "Priya Nair"),
]

# (ticker, fiscal_year, revenue, gross_profit, operating_income, net_income, ebitda,
#  r_and_d, capex, operating_cash_flow, total_assets, total_liabilities, total_debt,
#  cash_and_equiv, stockholders_equity, shares_out_m)
ANNUAL_FINANCIALS = [
    ("MRDP", 2022, 27518.0, 14860.0, 5120.0, 3890.0, 6840.0, 3100.0, 820.0, 6420.0, 78600.0, 57900.0, 10800.0, 15900.0, 20700.0, 1120.0),
    ("MRDP", 2023, 29771.0, 16430.0, 6010.0, 4580.0, 7850.0, 3340.0, 760.0, 7290.0, 82100.0, 59600.0, 11200.0, 16800.0, 22500.0, 1085.0),
    ("MRDP", 2024, 32850.0, 18725.0, 7227.0, 5486.0, 9180.0, 3610.0, 790.0, 8310.0, 86400.0, 61300.0, 10200.0, 17400.0, 25100.0, 1042.0),
    ("ARCS", 2022, 11200.0, 7952.0, 1456.0, 1180.0, 2680.0, 2800.0, 2100.0, 2540.0, 24500.0, 11800.0, 5200.0, 7100.0, 12700.0, 620.0),
    ("ARCS", 2023, 14560.0, 10629.0, 2330.0, 1910.0, 3920.0, 3490.0, 3400.0, 3850.0, 31200.0, 15400.0, 6100.0, 8200.0, 15800.0, 615.0),
    ("ARCS", 2024, 18928.0, 14007.0, 3407.0, 2790.0, 5490.0, 4353.0, 4850.0, 5420.0, 38900.0, 19200.0, 6800.0, 9400.0, 19700.0, 612.0),
    ("HLGE", 2022, 6400.0, 2944.0, 1280.0, 740.0, 2620.0, 190.0, 2150.0, 1980.0, 29400.0, 19800.0, 14200.0, 1800.0, 9600.0, 410.0),
    ("HLGE", 2023, 7104.0, 3410.0, 1563.0, 920.0, 3010.0, 215.0, 2380.0, 2390.0, 32600.0, 22100.0, 15300.0, 2050.0, 10500.0, 412.0),
    ("HLGE", 2024, 7956.0, 3978.0, 1909.0, 1145.0, 3520.0, 245.0, 2600.0, 2880.0, 36200.0, 24400.0, 16100.0, 2300.0, 11800.0, 415.0),
]

SEGMENT_REVENUE = [
    ("MRDP", 2023, "Branded Checkout", 16210.0),
    ("MRDP", 2023, "Cross-Border & FX", 7480.0),
    ("MRDP", 2023, "Merchant Lending & Services", 6081.0),
    ("MRDP", 2024, "Branded Checkout", 17750.0),
    ("MRDP", 2024, "Cross-Border & FX", 8420.0),
    ("MRDP", 2024, "Merchant Lending & Services", 6680.0),
    ("ARCS", 2023, "Cloud Compute", 7640.0),
    ("ARCS", 2023, "AI Inference Platform", 4220.0),
    ("ARCS", 2023, "Managed Vector Databases", 2700.0),
    ("ARCS", 2024, "Cloud Compute", 8890.0),
    ("ARCS", 2024, "AI Inference Platform", 6625.0),
    ("ARCS", 2024, "Managed Vector Databases", 3413.0),
    ("HLGE", 2023, "Utility Solar", 3920.0),
    ("HLGE", 2023, "Onshore Wind", 2184.0),
    ("HLGE", 2023, "Grid Battery Storage", 1000.0),
    ("HLGE", 2024, "Utility Solar", 4210.0),
    ("HLGE", 2024, "Onshore Wind", 2306.0),
    ("HLGE", 2024, "Grid Battery Storage", 1440.0),
]


def seed_database(db_path: Path = DB_PATH) -> Path:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE companies (
                ticker TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                sector TEXT NOT NULL,
                exchange TEXT NOT NULL,
                ceo TEXT NOT NULL
            );

            CREATE TABLE annual_financials (
                ticker TEXT NOT NULL,
                fiscal_year INTEGER NOT NULL,
                revenue REAL NOT NULL,
                gross_profit REAL NOT NULL,
                operating_income REAL NOT NULL,
                net_income REAL NOT NULL,
                ebitda REAL NOT NULL,
                r_and_d REAL NOT NULL,
                capex REAL NOT NULL,
                operating_cash_flow REAL NOT NULL,
                total_assets REAL NOT NULL,
                total_liabilities REAL NOT NULL,
                total_debt REAL NOT NULL,
                cash_and_equiv REAL NOT NULL,
                stockholders_equity REAL NOT NULL,
                shares_out_m REAL NOT NULL,
                PRIMARY KEY (ticker, fiscal_year),
                FOREIGN KEY (ticker) REFERENCES companies(ticker)
            );

            CREATE TABLE segment_revenue (
                ticker TEXT NOT NULL,
                fiscal_year INTEGER NOT NULL,
                segment TEXT NOT NULL,
                revenue REAL NOT NULL,
                PRIMARY KEY (ticker, fiscal_year, segment),
                FOREIGN KEY (ticker) REFERENCES companies(ticker)
            );
            """
        )
        cur.executemany("INSERT INTO companies VALUES (?, ?, ?, ?, ?)", COMPANIES)
        cur.executemany(
            "INSERT INTO annual_financials VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ANNUAL_FINANCIALS,
        )
        cur.executemany("INSERT INTO segment_revenue VALUES (?, ?, ?, ?)", SEGMENT_REVENUE)
        conn.commit()
    finally:
        conn.close()
    return db_path


if __name__ == "__main__":
    path = seed_database()
    print(f"Seeded financial SQLite database at: {path}")
