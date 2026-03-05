import itertools
from datetime import date
from pathlib import Path

import get_basic_descriptions
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rpy2.robjects as ro
from openpyxl import Workbook
from rpy2.robjects import pandas2ri
from scipy import stats
from scipy.stats import spearmanr as correlation

from my_tools import color_preset, data_location
from my_tools.color_preset import *
from my_tools.pyplot_helper import *


def get_data_r_s1ab():
    data_root = data_location.get_rootdir()
    rats = data_location.get_rats()
    regions = [
        "BLA",
        "PL5",
        "vCA1",
    ]
    c_types = ["ex", "inh"]

    sleep_fr = {}
    awake_fr = {}
    for region, c_type in itertools.product(regions, c_types):
        sleep_fr[region, c_type] = np.zeros([4, 0])
        awake_fr[region, c_type] = np.zeros([3, 0])

    for rat in rats:
        temp_sleep_fr, temp_awake_fr, clu_info_pd, _ = get_basic_descriptions.mean_fr(
            rat, data_root)

        for region in regions:
            cell_idx = clu_info_pd[clu_info_pd["region"]
                                   == region].index.to_numpy()
            cell_type = clu_info_pd.loc[cell_idx, "type"].to_numpy()
            for c_type in c_types:
                target = cell_idx[cell_type == c_type]
                if len(target) == 0:
                    continue
                sleep_fr[region, c_type] = np.concatenate(
                    [sleep_fr[region, c_type], temp_sleep_fr[:, target]], axis=1)
                awake_fr[region, c_type] = np.concatenate(
                    [awake_fr[region, c_type], temp_awake_fr[:, target]], axis=1)

    sleep_p_friedman = {}
    awake_p_friedman = {}

    sleep_chi2_friedman = {}
    awake_chi2_friedman = {}

    sleep_p_posthock = {}
    awake_p_posthock = {}

    sleep_stats_posthoc = {}
    awake_stats_posthoc = {}

    ro.r('library("PMCMRplus")')

    hc_names = ["Pre-conditioning", "Pre-extinction",
                "Post-extinction", "Post-retention"]
    behavior_names = ["Conditioning", "Extinction", "Retention"]
    pandas2ri.activate()
    for region, c_type in itertools.product(regions, c_types):
        for data_type in ["sleep", "awake"]:
            if data_type == "sleep":
                target = sleep_fr[region, c_type].T
                columns = hc_names
            else:
                target = awake_fr[region, c_type].T
                columns = behavior_names

            res = stats.friedmanchisquare(*np.log10(target.T + 1))
            chi2_friedman = res[0]
            p_friedman = res[1]

            target_pd = pd.DataFrame(np.log10(target + 1), columns=columns)
            target_pd = target_pd.reset_index()
            target_pd = target_pd.melt(
                id_vars="index", var_name="session", value_name="value")

            df_r = pandas2ri.py2rpy(target_pd)
            ro.globalenv["df_r"] = df_r
            ro.r("result <- frdAllPairsNemenyiTest(df_r$value, df_r$session, df_r$index)")
            res = ro.r("result")
            p_values = res.rx2("p.value")
            p_values = np.vstack(
                [np.full((1, p_values.shape[1]), np.nan), p_values])
            p_values = np.hstack(
                [p_values, np.full((p_values.shape[0], 1), np.nan)])
            p_values = np.where(np.isnan(p_values), p_values.T, p_values)
            stats_values = res.rx2("statistic")
            stats_values = np.vstack(
                [np.full((1, stats_values.shape[1]), np.nan), stats_values])
            stats_values = np.hstack(
                [stats_values, np.full((stats_values.shape[0], 1), np.nan)])
            stats_values = np.where(
                np.isnan(stats_values), stats_values.T, stats_values)

            if data_type == "sleep":
                sleep_p_friedman[region, c_type] = p_friedman
                sleep_chi2_friedman[region, c_type] = chi2_friedman
                sleep_p_posthock[region, c_type] = p_values
                sleep_stats_posthoc[region, c_type] = stats_values
            else:
                awake_p_friedman[region, c_type] = p_friedman
                awake_chi2_friedman[region, c_type] = chi2_friedman
                awake_p_posthock[region, c_type] = p_values
                awake_stats_posthoc[region, c_type] = stats_values

    return (
        sleep_fr,
        awake_fr,
        sleep_p_friedman,
        sleep_chi2_friedman,
        sleep_p_posthock,
        sleep_stats_posthoc,
        awake_p_friedman,
        awake_chi2_friedman,
        awake_p_posthock,
        awake_stats_posthoc,
        regions,
        c_types,
        hc_names,
        behavior_names,
    )


def plot_r_s1ab(fig, x, y, data, fontsize=8, colors={"BLA": "#FF0000", "vCA1": "#0000FF", "PL5": "#00FF00"}):
    (
        sleep_fr,
        awake_fr,
        sleep_p_friedman,
        sleep_chi2_friedman,
        sleep_p_posthock,
        sleep_stats_posthoc,
        awake_p_friedman,
        awake_chi2_friedman,
        awake_p_posthock,
        awake_stats_posthoc,
        regions,
        c_types,
        hc_names,
        behavior_names,
    ) = data

    states = ["awake", "sleep"]
    state_labels = {"sleep": "NREM in home-cage",
                    "awake": "Behavioral sessions"}
    c_labels = {"ex": "excitatory", "inh": "inhibitory"}

    width_per_session = 5
    height = 20
    margin_x = 25
    margin_y = 20
    left = x
    for state_index, state in enumerate(states):
        if state == "sleep":
            p_friedman, chi2_friedman, p_posthock, stats_posthoc = (
                sleep_p_friedman,
                sleep_chi2_friedman,
                sleep_p_posthock,
                sleep_stats_posthoc,
            )
            fr = sleep_fr
            x_labels = hc_names
        else:
            p_friedman, chi2_friedman, p_posthock, stats_posthoc = (
                awake_p_friedman,
                awake_chi2_friedman,
                awake_p_posthock,
                awake_stats_posthoc,
            )
            fr = awake_fr
            x_labels = behavior_names
        width = width_per_session * len(x_labels)
        for c_index, c_type in enumerate(c_types):
            sig_bar = {}
            ax = subplot_mm([left + c_index * (width_per_session *
                            7 + 2 * margin_x), y, width, height], fig=fig)

            if c_type == "ex":
                y_range = np.log10(np.array([0.3, 4]) + 1)
                y_tick_label = ["0.3", "1", "3"]
                y_tick = np.log10(np.array([0.3, 1, 3]) + 1)
            else:
                y_range = np.log10(np.array([3, 40]) + 1)
                y_tick_label = ["3", "10", "30"]
                y_tick = np.log10(np.array([3, 10, 30]) + 1)
            y_max = -np.inf * np.ones(fr[regions[0], c_types[0]].shape[0])

            for n, region in enumerate(regions):
                target = np.log10(fr[region, c_type].T + 1)
                x_val = np.arange(target.shape[1]) + (n - 1.5) / 20
                y_val = target.mean(axis=0)
                yerr = target.std(axis=0) / np.sqrt(target.shape[0] - 1)
                ax.errorbar(x_val, y_val, yerr=yerr, label=region,
                            color=colors[region], linewidth=1)
                y_max = np.maximum(y_max, (y_val + yerr))
                print(region, c_type, 10**y_val)

                if p_friedman[region, c_type] < 0.05:
                    indices = np.where(p_posthock[region, c_type] < 0.05)
                    indices = np.array(
                        [(i, j) for i, j in zip(indices[0], indices[1]) if i <= j])
                    for i, j in indices:
                        if (p_posthock[region, c_type][i, j]) < 0.001:
                            sig_txt = "***"
                        elif (p_posthock[region, c_type][i, j]) < 0.01:
                            sig_txt = "**"
                        elif (p_posthock[region, c_type][i, j]) < 0.05:
                            sig_txt = "*"
                        val = [sig_txt, region]
                        if (i, j) in sig_bar.keys():
                            sig_bar[(i, j)].append(val)
                        else:
                            sig_bar[(i, j)] = [val]
            ax.set_yticks(y_tick, y_tick_label)
            ax.legend(
                regions,
                bbox_to_anchor=(1.05, 1),
                loc="upper left",
                borderaxespad=0,
                fontsize=fontsize,
                frameon=False,
                handlelength=1.25,
                handleheight=0.5,
                labelspacing=0.2,
                handletextpad=0.2,
            )
            sig_pair = list(sig_bar.keys())
            x_pos = np.arange(target.shape[1])
            y_pos = y_max * np.ones_like(x_pos)

            ax.set_ylim(y_range)
            ylim = ax.get_ylim()
            text_y_coord = add_significance_auto(
                ax,
                sig_pair,
                x_pos,
                y_pos,
                significance_text="",
                gap=(ylim[1] - ylim[0]) * 0.05,
                y_offset=(ylim[1] - ylim[0]) * 0.075,
                small_gap=(ylim[1] - ylim[0]) * 0.02,
                fontsize=fontsize * 1.5,
                min_vertical_length=(ylim[1] - ylim[0]) * 0.1,
                base_x_offset=0.05,
                text_offset=(ylim[1] - ylim[0]) * (-0.12),
            )

            if sig_bar:
                for sig_x, sig_y in zip(sig_pair, text_y_coord):
                    n_sig = len(sig_bar[sig_x])
                    x_gap = abs(sig_x[1] - sig_x[0]) / (n_sig + 1)

                    conflict_candidates = [pair for pair, y in zip(
                        sig_pair, text_y_coord) if y > sig_y]
                    x_center = (sig_x[1] + sig_x[0]) / 2
                    for conflict_candidate in conflict_candidates:
                        if any([x == x_center for x in conflict_candidate]):
                            conflict = True
                            break
                    else:
                        conflict = False

                    if len(sig_bar[sig_x]) == 2:
                        jitter = 0.085
                    elif conflict:
                        jitter = -0.02
                    else:
                        jitter = 0
                    for idx, (txt, category) in enumerate(sig_bar[sig_x]):
                        ax.text(
                            min(sig_x) + (idx + 1) * x_gap +
                            jitter * (idx - 0.5) * 2,
                            sig_y - 0.0175 * (ylim[1] - ylim[0]),
                            txt,
                            ha="center",
                            va="center",
                            fontsize=fontsize * 1.5,
                            color=colors[category],
                        )

            ax.set_ylabel(f"Firing rate of\n{c_labels[c_type]} cells (Hz)")
            ax.set_title(state_labels[state], size=fontsize)
            ax.set_xticks(range(target.shape[1]))
            ax.set_xticklabels(x_labels, rotation=-25, ha="left")
            box_off()

        left = left + width + margin_x


def get_data_r_s1cde():
    data_dir = data_location.get_rootdir()
    rats = data_location.get_rats()
    template_y = 5
    regions = [
        "BLA",
        "PL5",
        "vCA1",
    ]

    sleep_fr = {}
    awake_fr = {}
    z_scored_weights = {}
    cell_type = {}
    ensemble_type = {}
    for region in regions:
        sleep_fr[region] = np.zeros((4, 0))
        awake_fr[region] = np.zeros((3, 0))
        z_scored_weights[region] = np.zeros((0,))
        cell_type[region] = np.zeros((0,))
        ensemble_type[region] = np.zeros((0,))

    for rat in rats:
        _, ica_weight, * \
            _ = joblib.load(data_dir / rat / "analyses" /
                            (rat + "-ica_weight.joblib"))
        temp_sleep_fr, temp_awake_fr, clu_info_pd, _ = get_basic_descriptions.mean_fr(
            rat, data_dir)

        _, ica_type, _ = joblib.load(
            data_dir / rat / "analyses" / (rat + "-ica_type-cue_and_extinction-ext.joblib"))

        for region in regions:
            weight_vectors = ica_weight[template_y]
            ensemble_id = weight_vectors.index[weight_vectors["region"] == region].to_numpy(
            )

            weights = weight_vectors.loc[ensemble_id, "weight"].values
            temp_weights = [(x - x.mean()) / x.std() for x in weights]
            cell_ids = weight_vectors.loc[ensemble_id, "cell_id"].values

            links = ica_type.loc[ica_type["region"] == region, "link"]

            for cell_id, z_scored_weight, link in zip(cell_ids, temp_weights, links):
                sleep_fr[region] = np.concatenate(
                    (sleep_fr[region], temp_sleep_fr[:, cell_id]), axis=1)
                awake_fr[region] = np.concatenate(
                    (awake_fr[region], temp_awake_fr[:, cell_id]), axis=1)
                z_scored_weights[region] = np.concatenate(
                    (z_scored_weights[region], z_scored_weight), axis=0)
                cell_type[region] = np.concatenate(
                    (cell_type[region], clu_info_pd.loc[cell_id, "type"]), axis=0)
                link_array = np.full_like(cell_id, link, dtype=object)
                ensemble_type[region] = np.concatenate(
                    (ensemble_type[region], link_array), axis=0)
    return sleep_fr, awake_fr, z_scored_weights, cell_type, ensemble_type, regions


def plot_r_s1c(fig, x, y, data, fontsize=8, colors={"vCA1": "#FF0000", "PL5": "#0000FF", "BLA": "#00FF00"}):
    sleep_fr, awake_fr, z_scored_weights, cell_type, ensemble_type, regions = data

    width = 20
    height = 20
    x_margin = 15
    y_margin = 15
    bin_size = 0.4
    n_bin_half = 15
    z_bin_border = np.arange(-(n_bin_half + 0.5) *
                             bin_size, (n_bin_half + 1.5) * bin_size, bin_size)

    bin_centers = (z_bin_border[1:] + z_bin_border[:-1]) / 2

    colors = color_preset.color_preset("regions")
    lw = 1.0
    ax = subplot_mm([x, y, width, height])
    for r_idx, region in enumerate(regions):
        cnt, _ = np.histogram(z_scored_weights[region], bins=z_bin_border)
        frac = cnt / cnt.sum() * 100
        ax.plot(bin_centers, frac, color=colors[region], label=region, lw=lw)
    box_off()
    ax.set_xlabel("Z-scored ICA weight")
    ax.set_ylabel("Fraction of cells (%)")
    ax.set_title("Distribution of ICA weights", fontsize=fontsize)
    ax.legend(
        loc="upper right",
        fontsize=fontsize,
        frameon=False,
        bbox_to_anchor=(1.3, 1.05),
        labelspacing=0.15,
        handlelength=1,
    )

    ax = subplot_mm([x + width + x_margin, y, width, height])
    ax.plot([-3, 3], [-3, 3], "k-", linewidth=lw)
    ks_stats = [(), (), ()]
    for r_idx, region in enumerate(regions):
        ks_d, ks_p = stats.kstest(z_scored_weights[region], "norm")
        ks_n = z_scored_weights[region].shape[0]
        (osm, osr), _ = stats.probplot(
            z_scored_weights[region], dist="norm", plot=None)
        ax.plot(osm, osr, "-", markersize=1,
                color=colors[region], label=region, lw=lw)
        ks_stats[r_idx] = (ks_d, ks_p, ks_n)
        if ks_p < 0.001:
            sig_txt = "***"
        elif ks_p < 0.01:
            sig_txt = "**"
        elif ks_p < 0.05:
            sig_txt = "*"
        else:
            sig_txt = ""

        text_mm(
            [x + width + x_margin + width * 0.1, y + height * 0.1 + r_idx * 2.5],
            r"$\it{D}$" + f" = {ks_d:.2f}{sig_txt}",
            fontsize=fontsize,
            color=colors[region],
        )
    box_off()
    ax.legend(
        loc="lower right",
        fontsize=fontsize,
        frameon=False,
        bbox_to_anchor=(1.4, 0.0),
        labelspacing=0.15,
        handlelength=1,
    )
    ax.set_xlabel("Normal distribution quantiles", fontsize=fontsize)
    ax.set_ylabel("ICA weight quantiles", fontsize=fontsize)
    ax.set_title("Q-Q plot of\nz-scored ICA weights", fontsize=fontsize)
    return ks_stats, regions


def plot_r_s1d(fig, x, y, data, fontsize=8, colors={"PL5": "#FF0000", "vCA1": "#0000FF", "BLA": "#00FF00"}):
    sleep_fr, awake_fr, z_scored_weights, cell_type, ensemble_type, regions = data
    width = 20
    height = 20
    x_margin = 15
    hc_idx = 2

    p_val = {}
    u_val = {}
    n_cell = {}
    for c_idx, c_type in enumerate(["ex", "inh"]):
        ax = subplot_mm([x + (width + x_margin) * c_idx,
                        y, width, height], fig=fig)

        if c_type == "ex":
            ylim = np.log10(np.array([0.05, 9.5]))
        else:
            ylim = np.log10(np.array([0.3, 70]))
        for r_idx, region in enumerate(regions):
            log_fr = np.log10(sleep_fr[region][hc_idx, :])
            top_pos = []
            for is_cont in [True, False]:
                if is_cont:
                    mask = (z_scored_weights[region] > 2.0) & (
                        log_fr > -np.inf) & (cell_type[region] == c_type)
                    pos = r_idx * 2 - 0.4
                    cont = mask
                    f_color = colors[region]
                    m_color = "w"
                else:
                    mask = (z_scored_weights[region] <= 2.0) & (
                        log_fr > -np.inf) & (cell_type[region] == c_type)
                    pos = r_idx * 2 + 0.4
                    not_cont = mask
                    f_color = "w"
                    m_color = colors[region]

                boxplot = ax.boxplot([log_fr[mask]], positions=[
                                     pos], widths=0.5, sym="", patch_artist=True)
                boxplot["boxes"][0].set_edgecolor(colors[region])
                boxplot["boxes"][0].set_facecolor(f_color)
                boxplot["medians"][0].set_color(m_color)
                for whisker in boxplot["whiskers"]:
                    whisker.set_color(colors[region])
                for cap in boxplot["caps"]:
                    cap.set_color(colors[region])
                top_pos.append(boxplot["whiskers"][1].get_ydata()[1])
            res = stats.mannwhitneyu(log_fr[cont], log_fr[not_cont])
            u_val[region, c_type] = res.statistic
            p_val[region, c_type] = res.pvalue
            n_cell[region, c_type] = (cont.sum(), not_cont.sum())
            if p_val[region, c_type] < 0.001:
                sig_txt = "***"
            elif p_val[region, c_type] < 0.01:
                sig_txt = "**"
            elif p_val[region, c_type] < 0.05:
                sig_txt = "*"
            else:
                sig_txt = "N.S."
            gap = (ylim[1] - ylim[0]) / height * 0.5
            bar_top = np.max(np.array(top_pos) + gap * 2)
            ax.plot(
                r_idx * 2 + 0.4 * np.array([-1, -1, 1, 1]),
                [top_pos[0] + gap, bar_top, bar_top, top_pos[1] + gap],
                "k-",
                linewidth=0.5,
            )
            ax.text(r_idx * 2, bar_top, sig_txt,
                    fontsize=fontsize, ha="center", va="bottom")

        ax.set_xticks([0, 2, 4], regions)
        box_off()
        ax.set_ylim(ylim)
        if c_type == "ex":
            ax.set_yticks(np.log10(np.array([0.1, 0.3, 1, 3])), [
                          "0.1", "0.3", "1", "3"])
            ax.set_title("Excitatory cells", fontsize=fontsize)
        else:
            ax.set_yticks(np.log10(np.array([0.3, 1, 3, 10, 30])), [
                          "0.3", "1", "3", "10", "30"])
            ax.set_title("Inhibitory cells", fontsize=fontsize)
        ax.set_ylabel("Firing rate (Hz)")

    legend_height = 1.5
    ax = subplot_mm([x, y + height + 5, width * 2 +
                    x_margin, legend_height + 2], fig=fig)
    ax.axis("off")
    ax.set_xlim([0, width * 2 + x_margin])
    ax.set_ylim([-1, legend_height + 1])
    ax.add_patch(plt.Rectangle((1, 0), 6, legend_height,
                 facecolor="k", edgecolor="k", linewidth=1))
    ax.text(8, legend_height / 2, "Contributing cells",
            fontsize=fontsize, ha="left", va="center", color="k")

    ax.add_patch(plt.Rectangle((30, 0), 6, legend_height,
                 facecolor="w", edgecolor="k", linewidth=1))
    ax.text(37, legend_height / 2, "Non-contributing cells",
            fontsize=fontsize, ha="left", va="center", color="k")

    return p_val, u_val, n_cell, regions, ["ex", "inh"]


def plot_r_s1e(fig, x, y, data, fontsize=8, colors={"vCA1": "#FF0000", "PL5": "#0000FF", "BLA": "#00FF00"}):
    sleep_fr, awake_fr, z_scored_weights, cell_type, ensemble_type, regions = data

    width = 20
    height = 20
    x_margin = 10
    y_margin = 17
    c_type_name = {"ex": "Excitatory", "inh": "Inhibitory"}
    stats_data = {}
    for r_idx, region in enumerate(regions):
        for c_idx, c_type in enumerate(["ex", "inh"]):
            ax = subplot_mm([x + (width + x_margin) * r_idx, y +
                            (height + y_margin) * c_idx, width, height], fig=fig)
            x_values = z_scored_weights[region][cell_type[region] == c_type]
            y_values = sleep_fr[region][2, cell_type[region] == c_type]

            x_values = x_values[y_values > 0]
            y_values = y_values[y_values > 0]

            y_values = np.log10(y_values)
            ax.scatter(x_values, y_values, 1, marker="o",
                       color=colors[region], alpha=0.5)
            ax.set_title(
                f"{region}\n{c_type_name[c_type]} cells", fontsize=fontsize)
            if c_type == "ex":
                ax.set_yticks(np.log10(np.array([0.1, 1, 10])), [
                              "0.1", "1", "10"])
                ax.set_ylim(np.log10(np.array((0.1, 11))))
            else:
                ax.set_yticks(np.log10(np.array([1, 3, 10, 30])), [
                              "1", "3", "10", "30"])
                ax.set_ylim(np.log10(np.array((0.5, 40))))
            ax.set_xlim([-3, 6])
            ax.set_xticks(np.arange(-3, 7, 3))
            if r_idx == 0:
                ax.set_ylabel("Firing rate (Hz)")
            ax.set_xlabel("Z-scored ICA weight")

            rho, p = correlation(x_values, y_values)
            stats_data[region, c_type] = (rho, p, x_values.shape[0])
            if p < 0.001:
                sig_text = "***"
            elif p < 0.01:
                sig_text = "**"
            elif p < 0.05:
                sig_text = "*"
            else:
                sig_text = ""
            text_mm(
                [x + (width + x_margin) * r_idx + width * 0.6, y +
                 (height + y_margin) * c_idx + height * 0.05],
                r"$\rho$" + f" = {rho:.2f}{sig_text}",
                color="k",
                fontsize=fontsize,
            )
            box_off()
    return stats_data, regions, ["ex", "inh"]


def stats_r_s1ab(ws, data, c_type="ex"):
    excel_fonts = excel_font_preset()
    (
        sleep_fr,
        awake_fr,
        sleep_p_friedman,
        sleep_chi2_friedman,
        sleep_p_posthock,
        sleep_stats_posthoc,
        awake_p_friedman,
        awake_chi2_friedman,
        awake_p_posthock,
        awake_stats_posthoc,
        regions,
        c_types,
        hc_names,
        behavior_names,
    ) = data

    ws.append(["Region", "State", "Session pair",
              "Statistical Test", "Statistical value", "P-value"])
    for cell in ws[1]:
        cell.font = excel_fonts["heading"]

    for state in ["awake", "sleep"]:
        if state == "awake":
            target = awake_fr
            state_name = "Behavioral sessions"
            p_friedman = awake_p_friedman
            chi2_friedman = awake_chi2_friedman
            p_posthock = awake_p_posthock
            stats_posthoc = awake_stats_posthoc
            session_names = behavior_names
        else:
            target = sleep_fr
            state_name = "NREM in home-cage"
            p_friedman = sleep_p_friedman
            chi2_friedman = sleep_chi2_friedman
            p_posthock = sleep_p_posthock
            stats_posthoc = sleep_stats_posthoc
            session_names = hc_names

        for region in regions:
            n_cell = target[region, c_type].shape[1]
            df = target[region, c_type].shape[0] - 1
            p = p_friedman[region, c_type]
            if p < 0.001:
                p_str = f"{p:.3e}"
            else:
                p_str = f"{p:.3f}"
            ws.append(
                [
                    region,
                    state_name,
                    "NA",
                    f"Friedman test (n = {n_cell})",
                    f"χ²₍{to_subscript(df)}₎ = {chi2_friedman[region, c_type]:.2f}",
                    p_str,
                ]
            )

            if p < 0.05:
                for i in range(len(session_names)):
                    for j in range(i + 1, len(session_names)):
                        p_post = p_posthock[region, c_type][i, j]
                        stat = stats_posthoc[region, c_type][i, j]
                        if p_post < 0.001:
                            p_str = f"{p_post:.3e}"
                        else:
                            p_str = f"{p_post:.3f}"
                        ws.append(
                            [
                                region,
                                state_name,
                                f"{session_names[i]} - {session_names[j]}",
                                f"Post-hoc Nemenyi test  (n = {n_cell})",
                                f"q = {stat:.2f}",
                                p_str,
                            ]
                        )

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = excel_fonts["default"]
    excel_auto_expand(ws)


def stats_r_s1c(ws, stats_data):
    ks_stats, regions = stats_data
    excel_fonts = excel_font_preset()
    ws.append(["Region", "Statistical Test", "Statistical value", "P-value"])
    for cell in ws[1]:
        cell.font = excel_fonts["heading"]
    for region, (ks_d, ks_p, ks_n) in zip(regions, ks_stats):
        if ks_p < 0.001:
            p_str = f"{ks_p:.3e}"
        else:
            p_str = f"{ks_p:.3f}"
        ws.append(
            [region, f"One-sample Kolmogorov-Smirnov test (n = {ks_n})", f"D = {ks_d:.2f}", p_str])
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = excel_fonts["default"]
    excel_auto_expand(ws)


def stats_r_s1d(ws, stats_data):
    p_val, u_val, n_cell, regions, c_types = stats_data
    excel_fonts = excel_font_preset()
    ws.append(["Cell type", "Region", "Statistical Test",
              "Statistical value", "P-value"])
    c_names = {"ex": "Excitatory", "inh": "Inhibitory"}
    for cell in ws[1]:
        cell.font = excel_fonts["heading"]
    for c_type in c_types:
        for region in regions:
            p = p_val[region, c_type]
            u = u_val[region, c_type]
            if p < 0.001:
                p_str = f"{p:.3e}"
            else:
                p_str = f"{p:.3f}"
            ws.append(
                [
                    c_names[c_type],
                    region,
                    f"Mann-Whitney U test (n = {n_cell[region, c_type][0]}, {n_cell[region, c_type][1]})",
                    f"U = {u:.2f}",
                    p_str,
                ]
            )

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = excel_fonts["default"]
    excel_auto_expand(ws)


def stats_r_s1e(ws, stats_data):
    stats_data, regions, c_types = stats_data
    excel_fonts = excel_font_preset()
    ws.append(["Cell type", "Region", "Statistical Test",
              "Statistical value", "P-value"])
    c_names = {"ex": "Excitatory", "inh": "Inhibitory"}
    for cell in ws[1]:
        cell.font = excel_fonts["heading"]
    for c_type in c_types:
        for region in regions:
            rho, p, n = stats_data[region, c_type]
            if p < 0.001:
                p_str = f"{p:.3e}"
            else:
                p_str = f"{p:.3f}"
            ws.append([c_names[c_type], region,
                      f"Spearman's correlation (n = {n})", f"ρ = {rho:.2f}", p_str])

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = excel_fonts["default"]
    excel_auto_expand(ws)


data_r_s1ab = get_data_r_s1ab()
data_r_s1cde = get_data_r_s1cde()
fontsize = 7
panel_fontsize = 9
plt.rcParams["font.size"] = fontsize
fig_s1 = fig_mm([174, 112])

color_ensembles = color_preset.color_preset("fate_category")
color_regions = color_preset.color_preset("regions")

x = 13
y = 5
plot_r_s1ab(fig_s1, x, y, data_r_s1ab, fontsize=fontsize, colors=color_regions)
text_mm((x - 12, y - 2), "A", fontsize=panel_fontsize, weight="bold", fig=fig_s1)
text_mm((x - 12 + 85, y - 2), "B",
        fontsize=panel_fontsize, weight="bold", fig=fig_s1)


x = 13
y = 45
stats_data_r_s1c = plot_r_s1c(
    fig_s1, x, y, data_r_s1cde, fontsize=fontsize, colors=color_regions)
text_mm((x - 12, y - 2), "C", fontsize=panel_fontsize, weight="bold", fig=fig_s1)


x = 13
y = 82
stats_data_r_s1d = plot_r_s1d(
    fig_s1, x, y, data_r_s1cde, fontsize=fontsize, colors=color_regions)
text_mm((x - 12, y - 2), "D", fontsize=panel_fontsize, weight="bold", fig=fig_s1)


x = 90
y = 45
stats_data_r_s1e = plot_r_s1e(
    fig_s1, x, y, data_r_s1cde, fontsize=fontsize, colors=color_regions)
text_mm((x - 12, y - 2), "E", fontsize=panel_fontsize, weight="bold", fig=fig_s1)
fig_dir = Path("~/Dropbox/coact_stability_paper/figures").expanduser()
stats_dir = Path("~/Dropbox/coact_stability_paper/stats").expanduser()

if not fig_dir.exists():
    fig_dir.mkdir(parents=True)
fig_s1.savefig(fig_dir / f"fig_S1_{date.today().strftime('%Y_%m%d')}.pdf")


wb = Workbook()
ws = wb.active
ws.title = "Figure S1A"
stats_r_s1ab(ws, data_r_s1ab, c_type="ex")

ws = wb.create_sheet("Figure S1B")
wb.active = ws
ws.title = "Figure S1B"
stats_r_s1ab(ws, data_r_s1ab, c_type="inh")

ws = wb.create_sheet("Figure S1C")
wb.active = ws
ws.title = "Figure S1C"
stats_r_s1c(ws, stats_data_r_s1c)

ws = wb.create_sheet("Figure S1D")
wb.active = ws
ws.title = "Figure S1D"
stats_r_s1d(ws, stats_data_r_s1d)

ws = wb.create_sheet("Figure S1E")
wb.active = ws
ws.title = "Figure S1E"
stats_r_s1e(ws, stats_data_r_s1e)

if not stats_dir.exists():
    stats_dir.mkdir(parents=True)
wb.save(stats_dir / f"fig_s1_{date.today().strftime('%Y_%m%d')}.xlsx")
