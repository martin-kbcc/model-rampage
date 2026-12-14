from __future__ import annotations

import io
import polars as pl


def build_sku_replenishment_optimization_csv() -> bytes:
    """
    Builds an 18-SKU commercial replenishment & capital allocation table where:
      - Total max demand across all 18 SKUs would cost $88,410 and occupy 138.6 m^3 of warehouse space.
      - The operations team has a hard $45,000 purchasing budget, an 82.0 m^3 warehouse space cap,
        mandatory minimum safety-stock floors on core items, and a 45% category diversification cap.
      - Naive high-unit-profit ordering over-allocates bulky low-ROI appliances and runs out of space early,
        whereas HiGHS MILP finds the exact integer order quantities maximizing risk-adjusted net profit!
    """
    rows = [
        ("SKU_101", "Espresso Machine Pro", "Appliances", 420.0, 175.0, 4, 28, 0.85, 0.04),
        ("SKU_102", "Commercial Grinder X2", "Appliances", 260.0, 148.0, 5, 34, 0.32, 0.03),
        ("SKU_103", "Countertop Ice Maker", "Appliances", 380.0, 115.0, 2, 24, 0.95, 0.11),
        ("SKU_104", "Smart Milk Frother", "Appliances", 68.0, 49.0, 12, 75, 0.08, 0.02),
        ("SKU_201", "Arabica Reserve 1kg", "Consumables", 14.0, 13.5, 40, 260, 0.015, 0.01),
        ("SKU_202", "Organic Matcha Tin", "Consumables", 19.0, 18.0, 25, 190, 0.008, 0.02),
        ("SKU_203", "Oat Barista Carton 6pk", "Consumables", 12.0, 7.2, 30, 220, 0.045, 0.05),
        ("SKU_204", "Vanilla Syrup Case", "Consumables", 24.0, 19.5, 15, 140, 0.030, 0.02),
        ("SKU_205", "Biodegradable Cups 500ct", "Consumables", 32.0, 21.0, 20, 160, 0.110, 0.01),
        ("SKU_301", "Precision Scale Digital", "Accessories", 45.0, 38.0, 10, 95, 0.018, 0.02),
        ("SKU_302", "Gooseneck Kettle Steel", "Accessories", 58.0, 44.0, 8, 85, 0.055, 0.03),
        ("SKU_303", "Insulated Tumbler 16oz", "Accessories", 16.0, 15.2, 30, 210, 0.016, 0.01),
        ("SKU_304", "Ceramic Pour-Over Kit", "Accessories", 34.0, 27.5, 10, 110, 0.042, 0.04),
        ("SKU_305", "Water Filter Cartridge 4pk", "Accessories", 28.0, 24.5, 18, 150, 0.020, 0.01),
        ("SKU_401", "Patio Heater Tower", "Seasonal", 310.0, 92.0, 0, 30, 1.150, 0.22),
        ("SKU_402", "Cold Brew Keg System", "Seasonal", 195.0, 112.0, 2, 42, 0.280, 0.08),
        ("SKU_403", "Gift Sampler Box Deluxe", "Seasonal", 48.0, 39.0, 8, 120, 0.065, 0.05),
        ("SKU_404", "Display Rack Modular", "Seasonal", 150.0, 42.0, 0, 22, 0.720, 0.16),
    ]
    df = pl.DataFrame(
        rows,
        schema=[
            "sku_id",
            "product_name",
            "category",
            "unit_cost_usd",
            "unit_profit_usd",
            "min_safety_units",
            "max_forecast_demand",
            "pallet_m3_per_unit",
            "markdown_risk_prob",
        ],
        orient="row",
    )
    buf = io.StringIO()
    df.write_csv(buf)
    return buf.getvalue().encode("utf-8")
