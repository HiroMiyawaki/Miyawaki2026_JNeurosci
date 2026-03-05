from datetime import date
from pathlib import Path

import get_basic_descriptions
import joblib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from openpyxl import Workbook
from scipy import stats
from scipy.stats import spearmanr as correlation

from my_tools import color_preset, data_location
from my_tools.color_preset import *
from my_tools.pyplot_helper import *


def get_data_r_s4abc():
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
    for region in regions:
        ensemble_type[region][ensemble_type[region]
                              == "maintained"] = "preserved"
        ensemble_type[region][ensemble_type[region]
                              == "initiated"] = "preserved"
        ensemble_type[region][ensemble_type[region]
                              == "terminated"] = "attenuated"
        ensemble_type[region][ensemble_type[region]
                              == "transient"] = "attenuated"
    return sleep_fr, awake_fr, z_scored_weights, cell_type, ensemble_type, regions


def plot_r_s4a(fig, x, y, data, fontsize=8, colors={"preserved": "#FF0000", "attenuated": "#0000FF"}):
    sleep_fr, awake_fr, z_scored_weights, cell_type, ensemble_type, regions = data

    width = 20
    height = 20
    x_margin = 8
    y_margin = 13
    links = ["preserved", "attenuated"]

    c_type_name = {"ex": "excitatory", "inh": "inhibitory"}
    stats_val = {}
    for r_idx, region in enumerate(regions):
        for c_idx, c_type in enumerate(["ex", "inh"]):
            ax = subplot_mm([x + (width + x_margin) * r_idx, y +
                            (height + y_margin) * c_idx, width, height], fig=fig)
            x_values = z_scored_weights[region][cell_type[region] == c_type]
            y_values = sleep_fr[region][2, cell_type[region] == c_type]
            e_types = ensemble_type[region][cell_type[region] == c_type]

            x_values = x_values[y_values > 0]
            e_types = e_types[y_values > 0]
            y_values = y_values[y_values > 0]
            ensemble_colors = [colors[x] for x in e_types]

            y_values = np.log10(y_values)
            ax.scatter(x_values, y_values, 1, marker="o",
                       color=ensemble_colors, alpha=0.5)
            if c_idx == 0:
                ax.set_title(f"{region}", fontsize=fontsize)
            if c_type == "ex":
                ax.set_yticks(np.log10(np.array([0.1, 1, 10])), [
                              "0.1", "1", "10"])
                ax.set_ylim(np.log10(np.array((0.1, 14))))
            else:
                ax.set_yticks(np.log10(np.array([1, 3, 10, 30])), [
                              "1", "3", "10", "30"])
                ax.set_ylim(np.log10(np.array((0.5, 40))))
            if r_idx == 0:
                ax.set_ylabel(
                    f"Firing rate of \n{c_type_name[c_type]} cells (Hz)")
            ax.set_xlabel("Z-scored ICA weight")

            text_mm(
                [x + (width + x_margin) * r_idx + 3, y +
                 (height + y_margin) * c_idx + (c_idx == 0) * 1],
                r"$\rho$ =",
                color="k",
                fontsize=fontsize,
            )
            for idx, link in enumerate(links):
                rho, p = correlation(
                    x_values[e_types == link], y_values[e_types == link])
                stats_val[(region, c_type, link)] = (
                    rho, p, sum(e_types == link))
                if p < 0.001:
                    sig_text = "***"
                elif p < 0.01:
                    sig_text = "**"
                elif p < 0.05:
                    sig_text = "*"
                else:
                    sig_text = ""
                text_mm(
                    [x + (width + x_margin) * r_idx + 7 + idx * 6, y +
                     (height + y_margin) * c_idx + (c_idx == 0) * 1],
                    f"{rho:.2f}{sig_text}",
                    color=colors[link],
                    fontsize=fontsize,
                )
                box_off()
            if (c_idx == 1) and (r_idx == 1):
                handles = [
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        markerfacecolor=colors[link],
                        markersize=4,
                        label=str.capitalize(link),
                    )
                    for link in links
                ]
                ax.legend(
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.4),
                    ncol=4,
                    handles=handles,
                    fontsize=fontsize,
                    frameon=False,
                    borderaxespad=0.1,
                    handletextpad=-0.1,
                )
    return stats_val, regions, c_type_name, links


def plot_r_s4b(fig_s2, x, y, data, fontsize=8, colors=color_preset.color_preset("preserved")):
    sleep_fr, awake_fr, z_scored_weights, cell_type, ensemble_type, regions = data
    width = 12
    height = 20
    x_margin = 7
    y_margin = 13

    ex = {}
    inh = {}
    links = ["preserved", "attenuated"]
    c_name = {"ex": "excitatory", "inh": "inhibitory"}
    stats_data = {}
    for r_idx, region in enumerate(regions):
        for link in links:
            mask = ensemble_type[region] == link
            weight = z_scored_weights[region][mask]
            fr = sleep_fr[region][2, mask]
            ei = cell_type[region][mask]

            ex[region, link] = fr[(weight > 2.0) & (ei == "ex")]
            inh[region, link] = fr[(weight > 2.0) & (ei == "inh")]

        for c_idx, c_type in enumerate(["ex", "inh"]):
            temp = []
            ax = subplot_mm(
                [x + (width + x_margin) * r_idx, y + (height + y_margin) * c_idx, width, height], fig=fig_s2
            )
            top_pos = []
            for idx, link in enumerate(links):
                if c_type == "ex":
                    values = np.log10(ex[region, link])
                    ylim = np.log10(np.array([0.05, 9]))
                    yticks = np.array([0.1, 0.3, 1, 3])
                else:
                    values = np.log10(inh[region, link])
                    ylim = np.log10(np.array([1, 50]))
                    yticks = np.array([1, 3, 10, 30])
                temp.append(values)
                bp = ax.boxplot(values, positions=[
                                idx], widths=0.4, sym="", patch_artist=True)
                bp["boxes"][0].set_linestyle("none")
                bp["boxes"][0].set_facecolor(colors[link])
                bp["medians"][0].set_color("k")
                for whisker in bp["whiskers"]:
                    whisker.set_color(colors[link])
                for cap in bp["caps"]:
                    cap.set_color(colors[link])
                box_off()
                top_pos.append(bp["whiskers"][1].get_ydata()[1])
            ax.set_ylim(ylim)
            ax.set_yticks(np.log10(yticks), yticks)
            ax.set_xticks([0, 1], ["Preserved", "Attenuated"],
                          rotation=-35, ha="left")
            if r_idx == 0:
                ax.set_ylabel(f"Firing rate of\n{c_name[c_type]} cells (Hz)")
            if c_idx == 0:
                ax.set_title(f"{region}", fontsize=fontsize)
            if len(temp[0]) > 0 and len(temp[1]) > 0:
                res = stats.mannwhitneyu(temp[0], temp[1])

                stats_data[(region, c_type)] = (res.statistic,
                                                res.pvalue, len(temp[0]), len(temp[1]))

                if res.pvalue < 0.001:
                    sig_txt = "***"
                elif res.pvalue < 0.01:
                    sig_txt = "**"
                elif res.pvalue < 0.05:
                    sig_txt = "*"
                else:
                    sig_txt = "N.S."
                gap = (ylim[1] - ylim[0]) / height * 0.5
                bar_top = np.max(np.array(top_pos) + gap * 2)
                ax.plot(
                    np.array([0, 0, 1, 1]), [top_pos[0] + gap, bar_top, bar_top, top_pos[1] + gap], "k-", linewidth=0.5
                )
                ax.text(0.5, bar_top, sig_txt, fontsize=fontsize,
                        ha="center", va="bottom")
    return stats_data, regions, c_name


def plot_r_s4c(fig, x, y, data, fontsize=8, colors={"preserved": "#FF0000", "attenuated": "#0000FF"}):
    sleep_fr, awake_fr, z_scored_weights, cell_type, ensemble_type, regions = data
    width = 20
    height = 20
    x_margin = 10
    y_margin = 13
    bin_size = 0.01
    n_bin_half = 500
    z_bin_border = np.arange(-(n_bin_half + 0.5) *
                             bin_size, (n_bin_half + 1.5) * bin_size, bin_size)

    bin_centers = (z_bin_border[1:] + z_bin_border[:-1]) / 2

    line_type = {"ex": "-", "inh": ":"}
    links = ["preserved", "attenuated"]
    stats_data = {}
    lw = 1.0
    for r_idx, region in enumerate(regions):
        weight = {}
        for l_idx, link in enumerate(links):
            ax = subplot_mm([x + (width + x_margin) * r_idx, y +
                            (height + y_margin) * l_idx, width, height], fig=fig)
            for c_type in ["ex", "inh"]:
                weight[link, c_type] = z_scored_weights[region][
                    (ensemble_type[region] == link) & (
                        cell_type[region] == c_type)
                ]
                cnt, _ = np.histogram(weight[link, c_type], bins=z_bin_border)
                frac = np.cumsum(cnt / cnt.sum() * 100)
                ax.plot(
                    bin_centers, frac, line_type[c_type], color=colors[link], label=region, lw=lw)
            res = stats.ks_2samp(weight[link, "ex"], weight[link, "inh"])
            stats_data[region, link] = (res.statistic, res.pvalue, len(
                weight[link, "ex"]), len(weight[link, "inh"]))
            enlarge_factor = 1.2
            if res.pvalue < 0.001:
                sig_txt = "***"
            elif res.pvalue < 0.01:
                sig_txt = "**"
            elif res.pvalue < 0.05:
                sig_txt = "*"
            else:
                sig_txt = "N.S."
                enlarge_factor = 1.0

            ax.text(-0.5, 50, sig_txt, ha="right", va="center",
                    fontsize=fontsize * enlarge_factor)
            ax.set_xlabel("z-scored weight", fontsize=fontsize)
            if l_idx == 0:
                ax.set_title(region, fontsize=fontsize)
            if r_idx == 0:
                ax.set_ylabel("Cumulative fraction\nof cells (%)",
                              fontsize=fontsize)
            box_off()
            ax.plot([0.5, 2], [30, 30], "k-", lw=lw)
            ax.text(2.5, 30, "Excitatory", fontsize=fontsize,
                    ha="left", va="center")
            ax.plot([0.5, 2], [18, 18], "k:", lw=lw)
            ax.text(2.5, 18, "Inhibitory", fontsize=fontsize,
                    ha="left", va="center")

    return stats_data, regions, links


def get_data_r_s4d():
    data_dir = data_location.get_rootdir()
    rats = data_location.get_rats()

    template_y = 5
    regions = [
        "BLA",
        "PL5",
        "vCA1",
    ]
    inh_fractions = {region: np.array([]) for region in regions}
    chance_fractions = {region: np.array([]) for region in regions}
    ensemble_types = {region: np.array([]) for region in regions}
    for rat in rats:
        _, ica_weight, * \
            _ = joblib.load(data_dir / rat / "analyses" /
                            (rat + "-ica_weight.joblib"))
        _, ica_type, _ = joblib.load(
            data_dir / rat / "analyses" / (rat + "-ica_type-cue_and_extinction-ext.joblib"))

        temp_sleep_fr, temp_awake_fr, clu_info_pd, _ = get_basic_descriptions.mean_fr(
            rat, data_dir)

        weight_vectors = ica_weight[template_y]

        for region in regions:
            ensemble_id = weight_vectors.index[weight_vectors["region"] == region].to_numpy(
            )
            weights = weight_vectors.loc[ensemble_id, "weight"].values
            temp_weights = [(x - x.mean()) / x.std() for x in weights]
            weight_vectors.loc[ensemble_id, "cell_id"].values
            cell_ids = weight_vectors.loc[ensemble_id, "cell_id"].values
            links = ica_type.loc[ica_type["region"] == region, "link"].values

            for cell_id, z_weight, link in zip(cell_ids, temp_weights, links):
                is_inh = clu_info_pd.loc[cell_id, "type"].values == "inh"
                is_ex = clu_info_pd.loc[cell_id, "type"].values == "ex"
                n_inh = is_inh[z_weight > 2].sum()
                n_ex = is_ex[z_weight > 2].sum()

                inh_fractions[region] = np.append(
                    inh_fractions[region], (n_inh / (n_inh + n_ex)))
                chance_fractions[region] = np.append(
                    chance_fractions[region], sum(is_inh) / (sum(is_inh) + sum(is_ex)))
                ensemble_types[region] = np.append(
                    ensemble_types[region], link)

    for region in regions:
        ensemble_types[region][ensemble_types[region]
                               == "maintained"] = "preserved"
        ensemble_types[region][ensemble_types[region]
                               == "initiated"] = "preserved"
        ensemble_types[region][ensemble_types[region]
                               == "terminated"] = "attenuated"
        ensemble_types[region][ensemble_types[region]
                               == "transient"] = "attenuated"

    return inh_fractions, chance_fractions, ensemble_types, regions


def plot_r_s4d(fig, x, y, data, fontsize=8, colors={"preserved": "#1f77b4", "attenuated": "#ff7f0e"}):
    inh_fractions, chance_fractions, ensemble_types, regions = data

    width = 12
    height = 17
    x_margin = 7
    ymax = {"BLA": 10, "PL5": 33, "vCA1": 130}
    y_ticks = {"BLA": [0, 5, 10], "PL5": [0, 10, 20, 30], "vCA1": [0, 50, 100]}
    stats_data = {}
    for r_idx, region in enumerate(regions):
        values = inh_fractions[region][np.isnan(
            inh_fractions[region]) == False] * 100
        chance = chance_fractions[region][np.isnan(
            chance_fractions[region]) == False] * 100
        e_types = ensemble_types[region][np.isnan(
            inh_fractions[region]) == False]

        ax = subplot_mm([x + (width + x_margin) * r_idx, y, width, height])
        ax.plot([-0.5, 1.5], [chance.mean(), chance.mean()],
                color="k", linestyle="--", linewidth=0.5)
        top_pos = []
        for idx, link in enumerate(["preserved", "attenuated"]):
            bp = ax.boxplot(values[e_types == link], positions=[
                            idx], widths=0.4, sym="", patch_artist=True)

            bp["boxes"][0].set_linestyle("none")
            bp["boxes"][0].set_facecolor(colors[link])
            bp["medians"][0].set_color("k")
            top_pos.append(bp["whiskers"][1].get_ydata()[1])

        ax.set_title(region, fontsize=fontsize)
        ax.set_xticks([0, 1], labels=["Preserved", "Attenuated"],
                      fontsize=fontsize, rotation=-35, ha="left")
        box_off()
        res = stats.mannwhitneyu(
            values[e_types == "preserved"], values[e_types ==
                                                   "attenuated"], alternative="two-sided"
        )
        n1 = sum(e_types == "preserved")
        n2 = sum(e_types == "attenuated")
        stats_data[region] = (res.statistic, res.pvalue, n1, n2)
        p_value = res.pvalue
        enlarge_factor = 1.2
        if p_value < 0.001:
            sig_txt = "***"
        elif p_value < 0.01:
            sig_txt = "**"
        elif p_value < 0.05:
            sig_txt = "*"
        else:
            sig_txt = "N.S."
            enlarge_factor = 1.0
        ax.set_ylim(-ymax[region] / 20, ymax[region])
        ax.set_yticks(y_ticks[region], y_ticks[region], fontsize=fontsize)
        ylim = ax.get_ylim()
        gap = (ylim[1] - ylim[0]) / height * 1
        ax.plot(
            np.array([0, 0, 1, 1]),
            [top_pos[0] + gap, max(top_pos) + gap * 2,
             max(top_pos) + gap * 2, top_pos[1] + gap],
            "k-",
            linewidth=0.5,
        )

        ax.text(
            0.5,
            max(top_pos) + gap * 2,
            sig_txt,
            fontsize=fontsize * enlarge_factor,
            horizontalalignment="center",
            verticalalignment="bottom",
        )
        if r_idx == 0:
            ax.set_ylabel("Fraction of\ninhibitory cells (%)",
                          fontsize=fontsize)
    return stats_data, regions


def get_data_r_s4e():
    data_dir = data_location.get_rootdir()
    rats = data_location.get_rats()

    target_hc = "homecage3"
    cv = np.zeros(0)
    e_type = np.zeros(0, dtype=object)
    e_region = np.zeros(0, dtype=object)

    for rat in rats:
        _, ensemble_info, _ = joblib.load(
            data_dir / rat / "analyses" /
            (rat + "-ica_type-cue_and_extinction-ext.joblib")
        )
        _, peak_time, peak_id, peak_height, _ = joblib.load(
            data_dir / rat / "analyses" /
            (rat + "-ica_react_event-cue_and_extinction-ext.joblib")
        )
        _, _, session_info, * \
            _ = joblib.load(data_dir / rat / (rat + "-basic_info.joblib"))
        _, sleep_states, * \
            _ = joblib.load(data_dir / rat / (rat + "-sleep_states.joblib"))
        t_range = session_info[session_info["name"] ==
                               target_hc][["start_t", "end_t"]].values[0]

        nrem = sleep_states[sleep_states["state"]
                            == "nrem"][["start_t", "end_t"]].values
        nrem = nrem[(nrem[:, 0] >= t_range[0]) & (nrem[:, 1] <= t_range[1]), :]

        ensemble_ids = ensemble_info.ic.values
        iei = {}
        for ic in ensemble_ids:
            iei[ic] = np.zeros(0)

        for t in nrem:
            subset_t = peak_time[(peak_time > t[0]) & (peak_time < t[1])]
            subset_id = peak_id[(peak_time > t[0]) & (peak_time < t[1])]

            for ic in ensemble_ids:
                iei[ic] = np.concatenate(
                    (iei[ic], np.diff(subset_t[subset_id == ic])))

        cv = np.concatenate(
            (cv, np.array([np.var(x) ** 0.5 / np.mean(x) for x in iei.values()])), axis=0)
        e_type = np.concatenate((e_type, ensemble_info["link"].values), axis=0)
        e_region = np.concatenate(
            (e_region, ensemble_info["region"].values), axis=0)

        e_type[e_type == "maintained"] = "preserved"
        e_type[e_type == "initiated"] = "preserved"
        e_type[e_type == "terminated"] = "attenuated"
        e_type[e_type == "transient"] = "attenuated"

    return cv, e_type, e_region


def plot_r_s4e(fig, x, y, data, fontsize=8, colors={"preserved": "#FF0000", "attenuated": "#0000FF"}):
    cv, e_type, e_region = data

    width = 12
    height = 20
    x_margin = 7
    regions = [
        "BLA",
        "PL5",
        "vCA1",
    ]
    ylim = {"BLA": (0, 2.5), "PL5": (0, 1.7), "vCA1": (0, 4.5)}
    yticks = {"BLA": [0, 1, 2], "PL5": [0, 0.5, 1, 1.5], "vCA1": [0, 2, 4]}
    stats_data = {}
    for r_idx, region in enumerate(regions):
        target_cv = cv[e_region == region]
        target_type = e_type[e_region == region]

        links = ["preserved", "attenuated"]

        res = stats.mannwhitneyu(
            *[target_cv[target_type == link] for link in links])
        stats_data[region] = (res.statistic, res.pvalue,
                              *(sum(target_type == link) for link in links))
        ax = subplot_mm([x + r_idx * (width + x_margin),
                        y, width, height], fig=fig)
        top_pos = []
        for idx, link in enumerate(links):
            values = target_cv[target_type == link]

            boxplot = ax.boxplot(values, positions=[
                                 idx], widths=0.4, sym="", patch_artist=True)
            boxplot["boxes"][0].set_linestyle("none")
            boxplot["boxes"][0].set_facecolor(colors[link])
            boxplot["medians"][0].set_color("k")
            top_pos.append(boxplot["whiskers"][1].get_ydata()[1])
            for whisker in boxplot["whiskers"]:
                whisker.set_color(colors[link])
            for cap in boxplot["caps"]:
                cap.set_color(colors[link])

        ax.set_xticks(range(len(links)))
        ax.set_xticklabels([str.capitalize(x)
                           for x in links], rotation=-35, ha="left")
        ax.set_title(region, fontsize=fontsize)
        if r_idx == 0:
            ax.set_ylabel("CV of\nensemble activation\nevent intervals")
        ax.set_ylim(ylim[region])
        ax.set_yticks(yticks[region])
        box_off()
        enlarge_factor = 1.2
        if res.pvalue < 0.05:
            if res.pvalue < 0.001:
                sig_txt = "***"
            elif res.pvalue < 0.01:
                sig_txt = "**"
            elif res.pvalue < 0.05:
                sig_txt = "*"
            else:
                break

            gap = (ylim[region][1] - ylim[region][0]) / height * 1
            bar_top = np.max(np.array(top_pos) + gap * 2)
            ax.plot(np.array([0, 0, 1, 1]), [
                    top_pos[0] + gap, bar_top, bar_top, top_pos[1] + gap], "k-", linewidth=0.5)
            ax.text(0.5, bar_top, sig_txt, fontsize=fontsize *
                    enlarge_factor, ha="center", va="bottom")
    return stats_data, regions


def stats_r_s4a(ws, stats_data):
    stats_val, regions, c_type_name, links = stats_data
    excel_fonts = excel_font_preset()

    ws.append(["Region", "Ensemble category", "Cell type",
              "Statistical Test", "Statistical value", "P-value"])
    for cell in ws[1]:
        cell.font = excel_fonts["heading"]

    for region in regions:
        for c_type in c_type_name.keys():
            for link in links:
                rho, p, n = stats_val[(region, c_type, link)]
                if p < 0.001:
                    p_str = f"{p:.2e}"
                else:
                    p_str = f"{p:.3f}"

                    ws.append(
                        [
                            region,
                            str.capitalize(link),
                            str.capitalize(c_type_name[c_type]),
                            f"Spearman's correlation (n = {n})",
                            f"ρ = {rho:.2f}",
                            p_str,
                        ]
                    )

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = excel_fonts["default"]
    excel_auto_expand(ws)


def stats_r_s4b(ws, stats_data):
    stats_val, regions, c_type_name = stats_data
    excel_fonts = excel_font_preset()

    ws.append(["Region", "Cell type", "Statistical Test",
              "Statistical value", "P-value"])

    for cell in ws[1]:
        cell.font = excel_fonts["heading"]

    for region in regions:
        for c_type in c_type_name.keys():
            if (region, c_type) not in stats_val.keys():
                continue
            u, p, n1, n2 = stats_val[(region, c_type)]
            if p < 0.001:
                p_str = f"{p:.2e}"
            else:
                p_str = f"{p:.3f}"

            ws.append(
                [
                    region,
                    str.capitalize(c_type_name[c_type]),
                    f"Mann-Whitney U test (n = {n1}, {n2})",
                    f"U = {u:.2f}",
                    p_str,
                ]
            )

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = excel_fonts["default"]
    excel_auto_expand(ws)


def stats_r_s4c(ws, stats_data):
    stats_val, regions, links = stats_data
    excel_fonts = excel_font_preset()

    ws.append(["Region", "Ensemble category", "Statistical Test",
              "Statistical value", "P-value"])

    for cell in ws[1]:
        cell.font = excel_fonts["heading"]
    for region in regions:
        for link in links:
            if (region, link) not in stats_val.keys():
                print(f"Skip {region}, {link}")
                continue
            u, p, n1, n2 = stats_val[(region, link)]
            if p < 0.001:
                p_str = f"{p:.2e}"
            else:
                p_str = f"{p:.3f}"

            ws.append([region, str.capitalize(
                link), f"Mann-Whitney U test (n = {n1}, {n2})", f"U = {u:.2f}", p_str])

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = excel_fonts["default"]
    excel_auto_expand(ws)


def stats_r_s4d(ws, stats_data):
    stats_val, regions = stats_data
    excel_fonts = excel_font_preset()

    ws.append(["Region", "Statistical Test", "Statistical value", "P-value"])

    for cell in ws[1]:
        cell.font = excel_fonts["heading"]
    for region in regions:
        u, p, n1, n2 = stats_val[region]
        if p < 0.001:
            p_str = f"{p:.2e}"
        else:
            p_str = f"{p:.3f}"

        ws.append(
            [region, f"Mann-Whitney U test (n = {n1}, {n2})", f"U = {u:.2f}", p_str])

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = excel_fonts["default"]
    excel_auto_expand(ws)


def stats_r_s4e(ws, stats_data):
    stats_data, regions = stats_data
    excel_fonts = excel_font_preset()

    ws.append(["Region", "Statistical Test", "Statistical value", "P-value"])

    for cell in ws[1]:
        cell.font = excel_fonts["heading"]
    for region in regions:
        u, p, n1, n2 = stats_data[region]
        if p < 0.001:
            p_str = f"{p:.2e}"
        else:
            p_str = f"{p:.3f}"

        ws.append(
            [region, f"Mann-Whitney U test (n = {n1}, {n2})", f"U = {u:.2f}", p_str])

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = excel_fonts["default"]
    excel_auto_expand(ws)


data_r_s4abc = get_data_r_s4abc()
data_r_s4d = get_data_r_s4d()
data_r_s4e = get_data_r_s4e()
fontsize = 7
panel_fontsize = 9
plt.rcParams["font.size"] = fontsize
fig_s4 = fig_mm([174, 145])

color_ensembles = color_preset.color_preset("preserved")
color_regions = color_preset.color_preset("regions")

x = 15
y = 5
stats_data_r_s4a = plot_r_s4a(
    fig_s4, x, y, data_r_s4abc, fontsize=fontsize, colors=color_ensembles)
text_mm((x - 14, y - 2), "A", fontsize=panel_fontsize, weight="bold", fig=fig_s4)


x = 114
y = 5
stats_data_r_s4b = plot_r_s4b(
    fig_s4, x, y, data_r_s4abc, fontsize=fontsize, colors=color_ensembles)
text_mm((x - 13, y - 2), "B", fontsize=panel_fontsize, weight="bold", fig=fig_s4)

x = 15
y = 79
stats_data_r_s4c = plot_r_s4c(
    fig_s4, x, y, data_r_s4abc, fontsize=fontsize, colors=color_ensembles)
text_mm((x - 14, y - 2), "C", fontsize=panel_fontsize, weight="bold", fig=fig_s4)

x = 115
y = 79
stats_data_r_s4d = plot_r_s4d(
    fig_s4, x, y, data_r_s4d, fontsize=fontsize, colors=color_preset.color_preset(
        "preserved")
)

text_mm((x - 13, y - 2), "D", fontsize=panel_fontsize, weight="bold", fig=fig_s4)

x = 115
y = 112

stats_data_r_s4e = plot_r_s4e(
    fig_s4, x, y, data_r_s4e, fontsize=fontsize, colors=color_ensembles)
text_mm((x - 13, y - 2), "E", fontsize=panel_fontsize, weight="bold", fig=fig_s4)

fig_dir = Path("~/Dropbox/coact_stability_paper/figures").expanduser()
stats_dir = Path("~/Dropbox/coact_stability_paper/stats").expanduser()

if not fig_dir.exists():
    fig_dir.mkdir(parents=True)
fig_s4.savefig(fig_dir / f"fig_S4_{date.today().strftime('%Y_%m%d')}.pdf")

wb = Workbook()
ws = wb.active
ws.title = "Figure S4A"
stats_r_s4a(ws, stats_data_r_s4a)

ws = wb.create_sheet("Figure S4B")
wb.active = ws
ws.title = "Figure S4B"
stats_r_s4b(ws, stats_data_r_s4b)

ws = wb.create_sheet("Figure S4C")
wb.active = ws
ws.title = "Figure S4C"
stats_r_s4c(ws, stats_data_r_s4c)

ws = wb.create_sheet("Figure S4D")
wb.active = ws
ws.title = "Figure S4D"
stats_r_s4d(ws, stats_data_r_s4d)

ws = wb.create_sheet("Figure S4E")
wb.active = ws
ws.title = "Figure S4E"
stats_r_s4e(ws, stats_data_r_s4e)

if not stats_dir.exists():
    stats_dir.mkdir(parents=True)
wb.save(stats_dir / f"fig_s4_{date.today().strftime('%Y_%m%d')}.xlsx")
