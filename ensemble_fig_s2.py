from datetime import date
from pathlib import Path

import joblib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import Workbook
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from my_tools import color_preset, data_location
from my_tools.color_preset import *
from my_tools.pyplot_helper import *


def get_data_r_s2ab():
    hc_idx = 3
    data_dir = data_location.get_rootdir()
    rats = data_location.get_rats()
    region_pairs = [("BLA", "PL5"), ("vCA1", "PL5"), ("BLA", "vCA1")]

    ccg_peaks = [[] for _ in range(len(region_pairs))]
    peak_significance = [[] for _ in range(len(region_pairs))]
    ratID = [[] for _ in range(len(region_pairs))]

    for raID, rat in enumerate(rats):
        metadata, ccg, shuffle, params = joblib.load(
            data_dir / rat / "analyses" /
            f"{rat}_icaReacZNCCG_CueAndExtinction-Ext.joblib"
        )
        center = (ccg["ccg"].shape[1] - 1) // 2
        peak = ccg["ccg"][hc_idx, center - 5: center + 5, :].max(axis=0)
        sig = ccg["significance"][hc_idx, :] == 1

        region = [params["region"][x - 1] for x in params["reactID"]]
        pair = [set((region[x[0]], region[x[1]]))
                for x in params["pair_id"].T - 1]
        for idx, pair_type in enumerate(region_pairs):
            mask = [x == set(pair_type) for x in pair]
            ccg_peaks[idx] = ccg_peaks[idx] + list(peak[mask])
            peak_significance[idx] = peak_significance[idx] + list(sig[mask])
            ratID[idx] = ratID[idx] + [raID] * sum(mask)

    for idx, pair_type in enumerate(region_pairs):
        ccg_peaks[idx] = np.array(ccg_peaks[idx])
        peak_significance[idx] = np.array(peak_significance[idx])
        ratID[idx] = np.array(ratID[idx])

    return region_pairs, ccg_peaks, peak_significance, ratID


def plot_r_s2a(
    fig,
    x,
    y,
    data,
    fontsize=8,
    colors={
        frozenset(("BLA", "PL5")): "#FF0000",
        frozenset(("PL5", "vCA1")): "#00FF00",
        frozenset(("vCA1", "BLA")): "#0000FF",
    },
):
    region_pairs, ccg_peaks, peak_significance, ratID = data

    bin_size = 0.004
    bin_edges = np.arange(-bin_size, 0.07, bin_size)

    width = 40
    width_inset = 20
    height_inset = 8
    height = 30
    x_margin = 15
    for idx, pair_type in enumerate(region_pairs):
        color = colors[frozenset(pair_type)]
        ax = subplot_mm((x + (width + x_margin) * idx,
                        y, width, height), fig=fig)
        all_cnt, _ = np.histogram(ccg_peaks[idx], bin_edges)
        sig_cnt, _ = np.histogram(
            ccg_peaks[idx][peak_significance[idx]], bin_edges)
        ax.bar((bin_edges[:-1] + bin_edges[1:]) / 2,
               all_cnt, width=bin_size, color="gray")
        ax.bar((bin_edges[:-1] + bin_edges[1:]) / 2,
               sig_cnt, width=bin_size, color=color)
        ax.set_title(f"{pair_type[0]}-{pair_type[1]}", fontsize=fontsize)
        ax.set_xlabel("Peak height (r)")
        ax.set_ylabel("# ensemble pairs")
        box_off(ax)
        rect = patches.Rectangle(
            (0.01, 0), 0.06, 8, color=None, edgecolor="k", linewidth=0.5, fill=False)
        ax.add_patch(rect)

        ax = subplot_mm((x + (width + x_margin) * idx + width -
                        width_inset - 2, y + 4, width_inset, height_inset))
        all_cnt, _ = np.histogram(ccg_peaks[idx], bin_edges)
        sig_cnt, _ = np.histogram(
            ccg_peaks[idx][peak_significance[idx]], bin_edges)
        ax.bar((bin_edges[:-1] + bin_edges[1:]) / 2,
               all_cnt, width=bin_size, color="gray")
        ax.bar((bin_edges[:-1] + bin_edges[1:]) / 2,
               sig_cnt, width=bin_size, color=color)
        ax.set_xlim(0.005, 0.07)
        ax.set_xticks([0.02, 0.04, 0.06])
        ax.set_ylim(0, 6)
        ax.set_yticks([0, 4, 8])
        ax.set_xlabel("Peak height (r)")
        ax.set_ylabel("# pairs")


def plot_r_s2b(
    fig,
    x,
    y,
    data,
    fontsize=8,
    colors={
        frozenset(("BLA", "PL5")): "#FF0000",
        frozenset(("PL5", "vCA1")): "#00FF00",
        frozenset(("vCA1", "BLA")): "#0000FF",
    },
):
    region_pairs, ccg_peaks, peak_significance, ratID = data

    width = 40
    height = 30
    x_margin = 15

    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    p_chi2 = [[] for _ in range(len(region_pairs))]
    chi2 = [[] for _ in range(len(region_pairs))]
    n_data = [[] for _ in range(len(region_pairs))]
    dof = [[] for _ in range(len(region_pairs))]

    rat_names = [[] for _ in range(len(region_pairs))]
    ymax = {frozenset(("BLA", "PL5")): 25, frozenset(
        ("PL5", "vCA1")): 19, frozenset(("BLA", "vCA1")): 55}

    for idx, pair_type in enumerate(region_pairs):
        ax = subplot_mm((x + (width + x_margin) * idx, y, width, height))
        color = colors[frozenset(pair_type)]
        cand_rat = np.unique(ratID[idx])
        x_labels = []
        individual_data = []
        x_total = peak_significance[idx].sum()
        n_total = len(peak_significance[idx])
        ci_total = proportion_confint(
            x_total, n_total, alpha=0.05, method="wilson")
        rect = patches.Rectangle(
            (-1, ci_total[0] * 100), len(cand_rat) + 1, (ci_total[1] - ci_total[0]) * 100, color="#999999"
        )
        ax.add_patch(rect)
        ax.plot([-1, len(cand_rat)], [x_total / n_total * 100]
                * 2, "-", color="k", lw=0.5)
        ax.plot([-1, len(cand_rat)], [0.5] * 2, "--", color="k", lw=0.5)
        chi2[idx] = np.zeros(len(cand_rat))
        p_chi2[idx] = np.zeros(len(cand_rat))
        dof[idx] = np.zeros(len(cand_rat), dtype=int)
        n_data[idx] = np.empty(len(cand_rat), dtype=object)
        rat_names[idx] = [f"Rat {alphabet[x]}" for x in cand_rat]
        for pos, rat_id in enumerate(cand_rat):
            val = peak_significance[idx][ratID[idx] == rat_id]
            xj = val.sum()
            nj = len(val)
            n_data[idx][pos] = (nj, n_total - nj)
            table = np.array(
                [[xj, nj - xj], [x_total - xj, n_total - nj]], dtype=float)
            chi2[idx][pos], p, dof[idx][pos], _ = stats.chi2_contingency(
                table, correction=True)
            p = p * len(cand_rat)
            p_chi2[idx][pos] = min(1.0, p)

            ci = proportion_confint(xj, nj, alpha=0.05, method="wilson")

            ax.plot([pos, pos], [ci[0] * 100, ci[1] * 100], color=color)
            ax.plot(pos, xj / nj * 100, "o", color=color, markersize=3)
            if p < 0.001:
                sig_txt = "***"
            elif p < 0.01:
                sig_txt = "**"
            elif p < 0.05:
                sig_txt = "*"
            else:
                sig_txt = "N.S."

            if sig_txt != "":
                gap = ymax[frozenset(pair_type)] / 20 * 21 / height * 1
                ax.text(pos, ci[1] * 100 + gap, sig_txt,
                        ha="center", va="bottom", fontsize=fontsize)

            x_labels.append(f"Rat {alphabet[rat_id]}")
        ax.set_ylim(-ymax[frozenset(pair_type)] /
                    20, ymax[frozenset(pair_type)])
        ax.set_ylabel("Fraction of pairs\nwith significant peak (%)")
        ax.set_xticks(np.arange(len(cand_rat)), x_labels,
                      rotation=-45, fontsize=fontsize, ha="left")
        ax.set_xlim(-1, len(cand_rat))
        ax.set_title(f"{pair_type[0]}-{pair_type[1]}", fontsize=fontsize)
        box_off(ax)
    return chi2, p_chi2, n_data, dof, rat_names, region_pairs


def stats_r_s2b(ws, stats_data):
    chi2, p_chi2, n_data, dof, rat_names, region_pairs = stats_data
    excel_fonts = excel_font_preset()
    ws.append(["Region pair", "Rat ID", "Statistical Test",
              "Statistical value", "Bonferroni adjusted p-value"])
    for cell in ws[1]:
        cell.font = excel_fonts["heading"]

    for idx, pair_type in enumerate(region_pairs):
        rats = rat_names[idx]
        for pos, rat in enumerate(rats):
            p = p_chi2[idx][pos]

            if p < 0.001:
                p_str = f"{p:.3e}"
            else:
                p_str = f"{p:.3f}"
            ws.append(
                [
                    f"{pair_type[0]} - {pair_type[1]}",
                    rat,
                    f"Chi-squared test (n = {n_data[idx][pos][0]}, {n_data[idx][pos][1]})",
                    f"χ²₍{to_subscript(dof[idx][pos])}₎ = {chi2[idx][pos]:.2f}",
                    p_str,
                ]
            )

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = excel_fonts["default"]
    excel_auto_expand(ws)


fontsize = 7
panel_fontsize = 9
fig_s2 = fig_mm([174, 95])
plt.rcParams["font.size"] = fontsize
colors = color_preset.color_preset("region_pairs")

data = get_data_r_s2ab()
x = 15
y = 5

plot_r_s2a(fig_s2, x, y, data, fontsize=fontsize, colors=colors)
text_mm((x - 13, y - 2), "A", fontsize=panel_fontsize, weight="bold", fig=fig_s2)

x = 15
y = 55
stats_data_r_s2b = plot_r_s2b(
    fig_s2, x, y, data, fontsize=fontsize, colors=colors)
text_mm((x - 13, y - 2), "B", fontsize=panel_fontsize, weight="bold", fig=fig_s2)

fig_dir = Path("~/Dropbox/coact_stability_paper/figures").expanduser()
stats_dir = Path("~/Dropbox/coact_stability_paper/stats").expanduser()

if not fig_dir.exists():
    fig_dir.mkdir(parents=True)

wb = Workbook()
ws = wb.active
ws.title = "Figure S2B"
stats_r_s2b(ws, stats_data_r_s2b)

if not stats_dir.exists():
    stats_dir.mkdir(parents=True)
wb.save(stats_dir / f"fig_s2_{date.today().strftime('%Y_%m%d')}.xlsx")
