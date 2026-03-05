from datetime import date
from pathlib import Path

import joblib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import Workbook
from scipy import stats

from my_tools import color_preset, data_location
from my_tools.pyplot_helper import *


def get_data_r_1b():
    data_dir = data_location.get_rootdir()
    rats = data_location.get_rats()
    freeze_duration = np.zeros((len(rats), 5), dtype=object)
    total_duration = np.zeros((len(rats), 5), dtype=object)

    for rat_idx, rat in enumerate(rats):
        _, freezes_df, _ = joblib.load(data_dir / rat / f"{rat}-freeze.joblib")
        _, cues_df, _ = joblib.load(data_dir / rat / f"{rat}-cues.joblib")
        _, sleep_df, *_ = joblib.load(data_dir /
                                      rat / f"{rat}-sleep_states.joblib")

        _, basic_info, session_df, * \
            _ = joblib.load(data_dir / rat / f"{rat}-basic_info.joblib")

        for ses_idx in range(5):
            if ses_idx == 2:
                continue

            session_t = session_df[session_df["is_behavior_session"]][[
                "start_t", "end_t"]].to_numpy()

            target_time = session_t[ses_idx, :]

            sleep_subset = sleep_df[(sleep_df["start_t"] < target_time[1]) & (
                sleep_df["end_t"] > target_time[0])]
            exclude_t = sleep_subset[sleep_subset["state"]
                                     != "wake"][["start_t", "end_t"]].to_numpy()

            cue_subset = cues_df[cues_df["session_idx"] == ses_idx]

            cue_t = pd.merge(
                cue_subset.loc[cue_subset.groupby("train_idx")["pip_idx"].idxmin(), [
                    "train_idx", "start_t"]],
                cue_subset.loc[cue_subset.groupby("train_idx")["pip_idx"].idxmax(), [
                    "train_idx", "end_t"]],
                on="train_idx",
            )[["start_t", "end_t"]].to_numpy()

            freeze_t = freezes_df[
                (freezes_df["end_t"] > target_time[0]) & (
                    freezes_df["start_t"] < target_time[1])
            ].to_numpy()

            t_edge = np.sort(cue_t.reshape(-1))
            t_edge = np.append(t_edge, target_time)

            frz_dur = np.zeros(len(t_edge) - 1)
            bin_dur = np.zeros(len(t_edge) - 1)

            for n in range(len(t_edge) - 1):
                ex_sub = exclude_t[(exclude_t[:, 0] < t_edge[n + 1])
                                   & (exclude_t[:, 1] > t_edge[n]), :]

                if ex_sub.shape[0] > 0:
                    if ex_sub[0, 0] < t_edge[n]:
                        ex_sub[0, 0] = t_edge[n]
                    if ex_sub[-1, 1] > t_edge[n + 1]:
                        ex_sub[-1, 1] = t_edge[n + 1]

                frz_sub = freeze_t[(freeze_t[:, 0] < t_edge[n + 1])
                                   & (freeze_t[:, 1] > t_edge[n]), :]
                if frz_sub.shape[0] > 0:
                    if frz_sub[0, 0] < t_edge[n]:
                        frz_sub[0, 0] = t_edge[n]
                    if frz_sub[-1, 1] > t_edge[n + 1]:
                        frz_sub[-1, 1] = t_edge[n + 1]

                dur = 0
                for frz in frz_sub:
                    ex = ex_sub[(ex_sub[:, 0] < frz[1]) &
                                (ex_sub[:, 1] > frz[0]), :]
                    if ex.shape[0] > 0:
                        if ex[0, 0] < frz[0]:
                            ex[0, 0] = frz[0]
                        if ex[-1, 1] > frz[1]:
                            ex[-1, 1] = frz[1]
                    dur += frz[1] - frz[0] - np.sum(ex[:, 1] - ex[:, 0])

                frz_dur[n] = dur
                bin_dur[n] = t_edge[n + 1] - t_edge[n]

                freeze_duration[rat_idx, ses_idx] = frz_dur
                total_duration[rat_idx, ses_idx] = bin_dur

    n_cue_def = 3
    frz = np.zeros((len(rats), 5, n_cue_def * 2))
    dur = np.zeros((len(rats), 5, n_cue_def * 2))
    pool_rate = np.zeros((5, 4), dtype=object)
    for target_idx in range(5):
        for n in range(4):
            pool_rate[target_idx, n] = []

        n_cue = n_cue_def
        if target_idx == 0:
            ses_idx = 0
            cue_offset = 0
            if n_cue > 4:
                n_cue = 4
        elif target_idx == 1:
            ses_idx = 1
            cue_offset = 0
            if n_cue > 12:
                n_cue = 12
        elif target_idx == 2:
            ses_idx = 3
            cue_offset = 0
            if n_cue > 8:
                n_cue = 8
        elif target_idx == 3:
            ses_idx = 3
            cue_offset = 2 * 8 + 1
        elif target_idx == 4:
            ses_idx = 4
            cue_offset = 0
            if n_cue > 8:
                n_cue = 8

        for rat_idx in range(len(rats)):
            frz[rat_idx, target_idx, :] = freeze_duration[rat_idx,
                                                          ses_idx][cue_offset: cue_offset + n_cue * 2]
            dur[rat_idx, target_idx, :] = total_duration[rat_idx,
                                                         ses_idx][cue_offset: cue_offset + n_cue * 2]

    f_rate = frz[:, :, :] / dur[:, :, :] * 100
    avg = np.nanmean(f_rate, axis=0)
    ste = np.nanstd(f_rate, axis=0) / (len(rats) ** 0.5)

    r = frz[:, :, :].sum(axis=2) / dur[:, :, :].sum(axis=2) * 100
    t_w, p_w = stats.wilcoxon(r[:, 2], r[:, 4])

    freeze_mean = avg[[0, 2, 4], :]
    freeze_ste = ste[[0, 2, 4], :]
    freeze_rate = r[:, [2, 4]]
    freeze_p = p_w
    freeze_t = t_w

    return freeze_mean, freeze_ste, freeze_rate, freeze_p, freeze_t


def plot_r_1b(
    fig, x, y, data, fontsize=8, color={"Baseline": "#777777", "Cue retrieval": "#FF7474", "Retention": "#7474FF"}
):
    freeze_mean, freeze_ste, freeze_rate, freeze_p, freeze_t = data
    session = ["Baseline", "Cue retrieval", "Retention"]
    trisec_width = 25
    mean_width = 7
    legend_width = 15
    x_gap = 26
    height = 20
    y_range = [0, 110]
    ax = subplot_mm([x, y, trisec_width, height], fig=fig)
    for n in range(3):
        ax.errorbar(
            np.arange(6) + (n - 1) * 0.1,
            freeze_mean[n, :],
            yerr=freeze_ste[n, :],
            fmt="-",
            color=color[session[n]],
            label=session[n],
            zorder=3,
        )

    for idx in range(3):
        rect = patches.Rectangle(
            [2 * idx - 0.5, 0], 1, 110, facecolor="#FFDD99", linestyle="none", zorder=1)
        ax.add_patch(rect)
    ax.set_xticks([0, 2, 4])
    ax.set_xticklabels(["1st", "2nd", "3rd"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(y_range)
    ax.set_xlim([-0.5, 6.2])
    ax.set_ylabel("Freeze (%)")
    ax.set_xlabel("Cue presentation")
    box_off(ax)
    ax = subplot_mm([x + trisec_width, y, legend_width, height], fig=fig)
    ax.set_xlim([0, legend_width])
    ax.set_ylim([height, 0])
    ones = np.ones(2)
    ax.plot([1, 4], 1 * ones, color=color["Cue retrieval"])
    ax.text(1, 2, "Cue-\nretrieval", ha="left", va="top",
            color=color["Cue retrieval"], fontsize=fontsize)
    ax.plot([1, 4], 9 * ones, color=color["Retention"])
    ax.text(1, 10, "Retention", ha="left", va="top",
            color=color["Retention"], fontsize=fontsize)
    ax.plot([1, 4], 17 * ones, color=color["Baseline"])
    ax.text(1, 18, "Baseline", ha="left", va="top",
            color=color["Baseline"], fontsize=fontsize)
    ax.axis("off")
    ax = subplot_mm([x + trisec_width + x_gap, y, mean_width, height], fig=fig)
    avg = freeze_rate.mean(axis=0)
    ste = freeze_rate.std(axis=0) / (freeze_rate.shape[0] ** 0.5)
    for n in range(len(avg)):
        ax.bar(n, avg[n], color=color[session[n + 1]])
        ax.plot([n, n], [avg[n], avg[n] + ste[n]], "-",
                lw=1.5, color=color[session[n + 1]])
    ax.plot(
        range(2),
        freeze_rate.T,
        "o",
        markersize=2,
        markerfacecolor="none",
        markeredgecolor="#666666",
        markeredgewidth=0.5,
    )
    ax.set_ylim(y_range)
    box_off(ax)
    ax.set_xticks(range(2))
    ax.set_xticklabels(session[1:], rotation=-30, ha="left")

    if freeze_p < 0.001:
        p_str = "***"
    elif freeze_p < 0.01:
        p_str = "**"
    elif freeze_p < 0.05:
        p_str = "*"
    else:
        p_str = ""
    ax.plot([0, 0, 1, 1], [102, 107, 107, 102], "k", lw=0.5)
    ax.text(0.5, 107, p_str, ha="center", va="center", fontsize=fontsize * 1.5)
    ax.set_ylabel("Freeze (%)")


def stats_r_1b(ws, data):
    freeze_mean, freeze_ste, freeze_rate, freeze_p, freeze_t = data
    excel_fonts = color_preset.excel_font_preset()
    ws.append(["Session", "Statistical Test", "Statistical value", "P-value"])

    for cell in ws[1]:
        cell.font = excel_fonts["heading"]

    if freeze_p < 0.001:
        p_str = f"{freeze_p:.3e}"
    else:
        p_str = f"{freeze_p:.3f}"

    ws.append(
        [
            "[Cue retrieval] vs [Retention]",
            f"Wilcoxon rank-sum test (n = {freeze_rate.shape[0]})",
            f"T = {freeze_t:.2f}",
            p_str,
        ]
    )

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = excel_fonts["default"]
    color_preset.excel_auto_expand(ws)


def plot_r_1a(fig, x, y, width=84, height=18, fontsize=8):
    ax = subplot_mm([x, y, width, height], fig=fig)
    ax.set_facecolor("lightgray")

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.tick_params(left=False, right=False, bottom=False,
                   top=False, labelleft=False, labelbottom=False)


data_r_1b = get_data_r_1b()


fontsize = 7
panel_fontsize = 9
plt.rcParams["font.size"] = fontsize
fig_1 = fig_mm([174, 35])

x = 10
y = 5
plot_r_1a(fig_1, x, y)
text_mm((x - 6, y - 1), "A", fontsize=panel_fontsize, weight="bold", fig=fig_1)

x = 107
y = 3
session_colors = color_preset.color_preset("sessions")
plot_r_1b(fig_1, x, y, data_r_1b, fontsize=fontsize, color=session_colors)
text_mm((x - 12, y + 1), "B", fontsize=panel_fontsize, weight="bold", fig=fig_1)
fig_dir = Path("~/Dropbox/coact_stability_paper/figures").expanduser()
stats_dir = Path("~/Dropbox/coact_stability_paper/stats").expanduser()

if not fig_dir.exists():
    fig_dir.mkdir(parents=True)
fig_1.savefig(fig_dir / f"fig_1_{date.today().strftime('%Y_%m%d')}.pdf")
wb = Workbook()
ws = wb.active
ws.title = "Figure 1B"
stats_r_1b(ws, data_r_1b)

if not stats_dir.exists():
    stats_dir.mkdir(parents=True)
wb.save(stats_dir / f"fig_1_{date.today().strftime('%Y_%m%d')}.xlsx")
