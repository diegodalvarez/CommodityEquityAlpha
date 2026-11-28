# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 14:10:00 2026

@author: Diego
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from   typing import Dict, List, Union

SECTOR_MAP = {
    "Energy"           : ["CL", "CO", "HO", "QS", "XB", "NG"],
    "Precious Metals"  : ["GC", "SI", "PL", "PA"],
    "Industrial Metals": ["HG", "LA", "LN", "LX", "LL", "LT"],
    "Grains & Oilseeds": ["C", "W", "S", "SM", "BO"],
    "Softs"            : ["CC", "KC", "CT", "SB"],
    "Livestock"        : ["LC", "FC", "LH"],
    "Carbon"           : ["MO"]}

FUT_SHORT = {
    "CL": "WTI Crude", "CO": "Brent", "HO": "Heating Oil", "QS": "Gas Oil", "XB": "Gasoline", "NG": "Nat Gas",
    "GC": "Gold", "SI": "Silver", "PL": "Platinum", "PA": "Palladium",
    "HG": "Copper", "LA": "Aluminum", "LN": "Nickel", "LX": "Zinc", "LL": "Lead", "LT": "Tin",
    "C" : "Corn", "W": "Wheat", "S": "Soybean", "SM": "Soy Meal", "BO": "Soy Oil",
    "CC": "Cocoa", "KC": "Coffee", "CT": "Cotton", "SB": "Sugar",
    "LC": "Live Cattle", "FC": "Feeder Cattle", "LH": "Lean Hogs",
    "MO": "Carbon"}

def _draw_brace(
        axes  : plt.Axes,
        x0    : float,
        x1    : float,
        y     : float,
        height: float,
        color : str = "#555555") -> None:

    xs    = np.linspace(x0, x1, 401)
    beta  = 12 / max(min(x1 - x0, 3.0), 0.5)
    half  = xs[: len(xs) // 2 + 1]
    curve = (1 / (1 + np.exp(-beta * (half - half[0]))) + 1 / (1 + np.exp(-beta * (half - half[-1]))))
    curve = np.concatenate([curve, curve[-2::-1]])
    ys    = y - (curve - curve.min()) / (curve.max() - curve.min()) * height

    axes.plot(xs, ys, color = color, lw = 1.2, clip_on = False, solid_capstyle = "round")

def get_etf_short(df_ticker: pd.DataFrame) -> Dict[str, str]:

    etf_short = (df_ticker[
        ["Ticker", "Name"]].
        drop_duplicates().
        assign(short = lambda x: x.Name.str.replace("VanEck", "").str.replace("ETF", "").str.replace(" and ", " & ").str.strip()).
        set_index("Ticker").
        short.
        to_dict())

    return etf_short

def etf_commodity_mapping_plot(
        df_ticker : pd.DataFrame,
        axes      : Union[plt.Axes, None] = None,
        sector_map: Dict[str, List[str]]  = SECTOR_MAP,
        fut_short : Dict[str, str]        = FUT_SHORT) -> plt.Axes:

    if axes is None:
        fig, axes = plt.subplots(figsize = (14, 5.3))

    etf_short = get_etf_short(df_ticker)
    fut_order = [fut for futs in sector_map.values() for fut in futs]
    counts    = df_ticker.groupby("Ticker").fut_ticker.count().sort_values(ascending = False)
    etf_order = counts.index.to_list()

    df_plot = (df_ticker.assign(
        x = lambda x: x.fut_ticker.map({fut: i for i, fut in enumerate(fut_order)}),
        y = lambda x: x.Ticker.map({etf: i for i, etf in enumerate(etf_order)})))

    start = 0
    for i, (sector, futs) in enumerate(sector_map.items()):

        if i % 2 == 0:
            axes.axvspan(start - 0.5, start + len(futs) - 0.5, color = "#F2F2F2", zorder = 0, lw = 0)

        _draw_brace(axes, start - 0.4, start + len(futs) - 0.6, y = -0.6, height = 0.3)

        axes.text(
            x = start + (len(futs) - 1) / 2, y = -0.98, s = sector,
            va = "bottom", ha = "center", fontsize = 10, color = "#333333")

        start += len(futs)

    axes.scatter(df_plot.x, df_plot.y, s = 90, color = "#1F3A5F", zorder = 3)

    for i, etf in enumerate(etf_order):

        axes.text(
            x = -0.9, y = i - 0.1, s = "{} ({})".format(etf, counts[etf]),
            ha = "right", va = "center", fontsize = 10.5, fontweight = "bold", color = "#222222")

        axes.text(
            x = -0.9, y = i + 0.22, s = etf_short[etf],
            ha = "right", va = "center", fontsize = 8.5, color = "#777777")

    axes.set_xticks(range(len(fut_order)))
    axes.set_xticklabels([fut_short[fut] for fut in fut_order], fontsize = 9.5, rotation = 45, ha = "right", rotation_mode = "anchor")

    axes.set_yticks(range(len(etf_order)))
    axes.set_yticklabels([])

    axes.set_xlim(-0.6, len(fut_order) - 0.4)
    axes.set_ylim(len(etf_order) - 0.5, -0.5)
    axes.tick_params(length = 0)
    axes.grid(axis = "y", color = "#DDDDDD", lw = 0.8, zorder = 1)

    for spine in axes.spines.values():
        spine.set_visible(False)

    axes.set_title("ETF to Commodity Futures Mapping ({} Pairs)".format(len(df_ticker)), pad = 48, fontsize = 12)
    plt.tight_layout()

    return axes
