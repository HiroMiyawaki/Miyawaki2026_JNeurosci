from datetime import date
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

from my_tools import data_location
from my_tools.pyplot_helper import *


def get_data_rev_table1():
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


def plot_rev_table_1(fig, data, fontsize=8, regions=["BLA", "PL5", "vCA1"]):
    cell_width = 30
    header_width = 15
    cell_height = 6
    margin = 2
    width = header_width + cell_width * 3 + margin * 2
    height = cell_height * 4 + margin * 2

    ensemble_regions, ensemble_names, ses_names, ensemble_rats, ch = data

    ax = subplot_mm((0, 0, width, height))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    zeros = np.zeros(2)
    for temp_id, temp_name in enumerate(ses_names):
        ax.text(
            header_width + cell_width * (temp_id + 0.5) + margin,
            cell_height * 0.5 + margin,
            f"{ensemble_names[temp_name]}-ensembles",
            ha="center",
            va="center",
            fontsize=fontsize,
        )

    for reg_idx, region in enumerate(regions):
        ax.text(
            header_width * 0.5 + margin,
            cell_height * (reg_idx + 1.5) + margin,
            region,
            ha="center",
            va="center",
            fontsize=fontsize,
        )
        for temp_id, temp_name in enumerate(ses_names):
            n_ensemble = sum([x == region for x in ensemble_regions[temp_id]])
            ax.text(
                header_width + cell_width * (temp_id + 0.5) + margin,
                cell_height * (reg_idx + 1.5) + margin,
                f"{n_ensemble} ensembles",
                ha="center",
                va="center",
                fontsize=fontsize,
            )
    ax.plot([0, width], margin + zeros, lw=1, color="black", clip_on=False)
    ax.plot([0, width], cell_height * 4 + margin +
            zeros, lw=1, color="black", clip_on=False)
    ax.plot([header_width + margin, width - margin], cell_height +
            margin + zeros, lw=0.5, color="black", clip_on=False)

    ax.axis("off")


def plot_rev_table_s2(fig, data, fontsize=8, regions=["BLA", "PL5", "vCA1"]):
    ensemble_regions, ensemble_names, ses_names, ensemble_rats, ch = data

    rats = sorted(ch.keys())
    regions = ["BLA", "PL5", "vCA1"]
    ensemble_rats = [np.array(x) for x in ensemble_rats]
    ensemble_regions = [np.array(x) for x in ensemble_regions]

    cell_width = 30
    header_width = 15
    cell_height = 6
    margin = 2
    width = header_width + cell_width * 3 + margin * 2
    height = cell_height * (len(rats) + 3) + margin * 2

    ax = subplot_mm((0, 0, width, height))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    zeros = np.zeros(2)

    ax.text(
        margin + header_width + cell_width * 1.5,
        cell_height * 0.5 + margin,
        "Brain region",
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

    for rat_idx, rat in enumerate(rats):
        reg = [[], [], []]
        for idx in range(3):
            reg[idx] = ensemble_regions[idx][ensemble_rats[idx] == rat]

        ax.text(
            header_width * 0.5 + margin,
            cell_height * (rat_idx + 2.5) + margin,
            f"Rat {rat[0].upper()}",
            ha="center",
            va="center",
            fontsize=fontsize,
        )
        for reg_idx, region in enumerate(regions):
            if region in ch[rat]:
                cnt_txt = ", ".join([str(sum(reg[idx] == region))
                                    for idx in range(3)])
            else:
                cnt_txt = "\u2013"

            ax.text(
                header_width + cell_width * (reg_idx + 0.5) + margin,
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
        cnt_txt = ", ".join(
            str(sum(ensemble_regions[idx] == region)) for idx in range(3))
        ax.text(
            header_width + cell_width * (reg_idx + 0.5) + margin,
            cell_height * (len(rats) + 2.5) + margin,
            cnt_txt,
            ha="center",
            va="center",
            fontsize=fontsize,
        )
    ax.plot([0, width], margin + zeros, lw=1, color="black", clip_on=False)
    ax.plot([0, width], cell_height * (len(rats) + 3) +
            margin + zeros, lw=1, color="black", clip_on=False)

    ax.plot([header_width + margin, width - margin], cell_height +
            margin + zeros, lw=0.5, color="black", clip_on=False)
    ax.plot([margin, width - margin], cell_height * 2 +
            margin + zeros, lw=0.5, color="black", clip_on=False)
    ax.plot(
        [margin, width - margin], cell_height * (len(rats) + 2) + margin + zeros, lw=0.5, color="black", clip_on=False
    )

    ax.axis("off")


fontsize = 7
table_1 = fig_mm([110, 30])
plt.rcParams["font.size"] = fontsize

data_r_t1 = get_data_rev_table1()
plot_rev_table_1(table_1, data_r_t1, fontsize=fontsize)

fig_dir = Path("~/Dropbox/coact_stability_paper/figures").expanduser()
if not fig_dir.exists():
    fig_dir.mkdir(parents=True)

table_1.savefig(fig_dir / f"table_1_{date.today().strftime('%Y_%m%d')}.pdf")

fontsize = 7
plt.rcParams["font.size"] = fontsize
table_s2 = fig_mm([109, 112])
plot_rev_table_s2(table_s2, data_r_t1, fontsize=fontsize)


fig_dir = Path("~/Dropbox/coact_stability_paper/figures").expanduser()
if not fig_dir.exists():
    fig_dir.mkdir(parents=True)

table_s2.savefig(fig_dir / f"table_S2_{date.today().strftime('%Y_%m%d')}.pdf")
