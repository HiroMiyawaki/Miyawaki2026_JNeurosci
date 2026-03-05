from datetime import date
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

from my_tools import data_location
from my_tools.pyplot_helper import *


def get_data_rev_table_s1_left():
    data_dir = data_location.get_rootdir()
    rats = data_location.get_rats()

    regions = ["BLA", "PL5", "vCA1"]
    c_type = ["ex", "inh", "nc"]
    cell_sum = np.zeros((len(regions), 3), dtype=int)
    cell_count = np.empty((len(rats), len(regions)), dtype=object)
    for rat_idx, rat in enumerate(rats):
        _, _, clu_info, * \
            _ = joblib.load(data_dir / rat / f"{rat}-ok_spikes.joblib")
        _, _, _, ch_info, * \
            _ = joblib.load(data_dir / rat / f"{rat}-basic_info.joblib")

        for reg_idx, region in enumerate(regions):
            if any(ch_info.name == region):
                cell_types = clu_info[clu_info.region == region].type
                cnt = np.zeros(len(c_type), dtype=int)
                for i, t in enumerate(c_type):
                    cnt[i] = sum(cell_types == t)
                    cell_sum[reg_idx, i] += cnt[i]
                cell_count[rat_idx, reg_idx] = ", ".join(cnt.astype(str))
            else:
                cell_count[rat_idx, reg_idx] = "\u2013"
    cell_sum = np.array([", ".join(row.astype(str)) for row in cell_sum])
    return cell_count, rats, regions, c_type, cell_sum


def get_data_rev_table_s1_right():
    data_dir = data_location.get_rootdir()
    rats = data_location.get_rats()
    ses_names = ["conditioning", "cue_and_extinction-ext",
                 "retention_of_extinction"]
    ensemble_names = {
        "conditioning": "Conditioning",
        "cue_and_extinction-ext": "Extinction",
        "retention_of_extinction": "Retention",
    }
    ensemble_regions = [[], [], []]
    ensemble_rats = [[], [], []]
    ch = {}

    for rat in rats:
        _, ica_weight, template_info, _ = joblib.load(
            data_dir / rat / "analyses" / f"{rat}-ica_weight.joblib")

        _, _, _, ch_info, * \
            _ = joblib.load(data_dir / rat / f"{rat}-basic_info.joblib")
        ch[rat] = sorted(set(ch_info.name.values))
        for n, ses_name in enumerate(ses_names):
            idx = np.where(template_info["name"] == ses_name)[0][0]
            ensemble_regions[n] = ensemble_regions[n] + \
                list(ica_weight[idx]["region"].values)
            ensemble_rats[n] = ensemble_rats[n] + \
                [rat] * len(ica_weight[idx]["region"])

    return ensemble_regions, ensemble_names, ses_names, ensemble_rats, ch


data_t_s1_left = get_data_rev_table_s1_left()
data_t_s1_right = get_data_rev_table_s1_right()


def plot_rev_table_s1(fig, data_left, data_right, fontsize=8):
    cell_count, rats, regions, c_type, cell_sum = data_left
    ensemble_regions, ensemble_names, ses_names, ensemble_rats, ch = data_right

    ensemble_rats = [np.array(x) for x in ensemble_rats]
    ensemble_regions = [np.array(x) for x in ensemble_regions]

    cell_width = 20
    header_width = 20
    lr_gap = 6
    cell_height = 6
    margin = 2
    width = header_width + cell_width * 6 + margin * 2 + lr_gap
    height = cell_height * (len(rats) + 3) + margin * 2

    ax = subplot_mm((0, 0, width, height))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    zeros = np.zeros(2)

    ax.text(
        margin + header_width + cell_width * 1.5,
        cell_height * 0.5 + margin,
        "Number of units",
        ha="center",
        va="center",
        fontsize=fontsize,
    )

    ax.text(
        margin + header_width + cell_width * 4.5 + lr_gap,
        cell_height * 0.5 + margin,
        "Number of ensembles",
        ha="center",
        va="center",
        fontsize=fontsize,
    )

    ax.text(
        header_width * 0.5 + margin, cell_height * 1.5 + margin, "Rat ID", ha="center", va="center", fontsize=fontsize
    )

    for reg_idx, region in enumerate(regions):
        ax.text(
            header_width + cell_width * (reg_idx + 0.5) + margin,
            cell_height * 1.5 + margin,
            f"{region}",
            ha="center",
            va="center",
            fontsize=fontsize,
        )
        ax.text(
            header_width + cell_width * (reg_idx + 3.5) + margin + lr_gap,
            cell_height * 1.5 + margin,
            f"{region}",
            ha="center",
            va="center",
            fontsize=fontsize,
        )

    for rat_idx, rat in enumerate(rats):
        ax.text(
            header_width * 0.5 + margin,
            cell_height * (rat_idx + 2.5) + margin,
            f"Rat {rat[0].upper()}",
            ha="center",
            va="center",
            fontsize=fontsize,
        )
        for reg_idx, region in enumerate(regions):
            ax.text(
                header_width + cell_width * (reg_idx + 0.5) + margin,
                cell_height * (rat_idx + 2.5) + margin,
                f"{cell_count[rat_idx, reg_idx]}",
                ha="center",
                va="center",
                fontsize=fontsize,
            )

        reg = [[], [], []]
        for idx in range(3):
            reg[idx] = ensemble_regions[idx][ensemble_rats[idx] == rat]

        for reg_idx, region in enumerate(regions):
            if region in ch[rat]:
                cnt_txt = ", ".join([str(sum(reg[idx] == region))
                                    for idx in range(3)])
            else:
                cnt_txt = "\u2013"
            ax.text(
                header_width + cell_width * (reg_idx + 3.5) + margin + lr_gap,
                cell_height * (rat_idx + 2.5) + margin,
                cnt_txt,
                ha="center",
                va="center",
                fontsize=fontsize,
            )

    ax.text(
        header_width * 0.5 + margin,
        cell_height * (len(rats) + 2.5) + margin,
        "Total",
        ha="center",
        va="center",
        fontsize=fontsize,
    )
    for reg_idx, region in enumerate(regions):
        ax.text(
            header_width + cell_width * (reg_idx + 0.5) + margin,
            cell_height * (len(rats) + 2.5) + margin,
            f"{cell_sum[reg_idx]}",
            ha="center",
            va="center",
            fontsize=fontsize,
        )

    for reg_idx, region in enumerate(regions):
        cnt_txt = ", ".join(
            str(sum(ensemble_regions[idx] == region)) for idx in range(3))
        ax.text(
            header_width + cell_width * (reg_idx + 3.5) + margin + lr_gap,
            cell_height * (len(rats) + 2.5) + margin,
            cnt_txt,
            ha="center",
            va="center",
            fontsize=fontsize,
        )

    ax.plot([0, width], margin + zeros, lw=1, color="black", clip_on=False)
    ax.plot([0, width], cell_height * (len(rats) + 3) +
            margin + zeros, lw=1, color="black", clip_on=False)

    ax.plot(
        [header_width + margin, header_width + cell_width * 3],
        cell_height + margin + zeros,
        lw=0.5,
        color="black",
        clip_on=False,
    )

    ax.plot(
        [header_width + margin + cell_width * 3 + lr_gap,
            header_width + margin + lr_gap + cell_width * 6],
        cell_height + margin + zeros,
        lw=0.5,
        color="black",
        clip_on=False,
    )

    ax.plot([margin, width - margin], cell_height * 2 +
            margin + zeros, lw=0.5, color="black", clip_on=False)
    ax.plot(
        [margin, width - margin], cell_height * (len(rats) + 2) + margin + zeros, lw=0.5, color="black", clip_on=False
    )

    ax.axis("off")


data_r_t1_left = get_data_rev_table_s1_left()
data_r_t1_right = get_data_rev_table_s1_right()
fontsize = 7
table_s1 = fig_mm([150, 112])
plt.rcParams["font.size"] = fontsize

plot_rev_table_s1(table_s1, data_r_t1_left, data_r_t1_right, fontsize=fontsize)

fig_dir = Path("~/Dropbox/coact_stability_paper/figures").expanduser()
if not fig_dir.exists():
    fig_dir.mkdir(parents=True)

table_s1.savefig(fig_dir / f"table_S1_{date.today().strftime('%Y_%m%d')}.pdf")
