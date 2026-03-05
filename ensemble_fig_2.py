import math
from datetime import date
from pathlib import Path

import joblib
import matplotlib.cm as cm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from scipy.signal import find_peaks

from my_tools import color_preset, data_location, get_fr
from my_tools.pyplot_helper import *


def get_data_r_2a():
    data_dir = data_location.get_rootdir()
    rats = data_location.get_rats()

    rat = rats[12]
    bin_size = 60.0

    _, sleep_state, * \
        _ = joblib.load(data_dir / rat / (rat + "-sleep_states.joblib"))
    _, spikes, cluster_info, * \
        _ = joblib.load(data_dir / rat / (rat + "-ok_spikes.joblib"))
    _, basic_info, session_info, * \
        _ = joblib.load(data_dir / rat / (rat + "-basic_info.joblib"))

    fr, tbin, c_id = get_fr.in_tbin(
        spikes, basic_info["t_range"], bin_size=bin_size, smooth_sigma=bin_size)
    tbin_edge = np.hstack((tbin - bin_size / 2, tbin[-1] + bin_size / 2))

    return fr, tbin_edge, cluster_info, basic_info, sleep_state, session_info


def plot_r_2a(fig, x, y, data, fontsize=8):
    fr, tbin_edge, cluster_info, basic_info, sleep_state, session_info = data

    width = 149
    h_per_cell = 0.4
    y_gap = 2
    y_stack = y
    gap_for_colorbar = 1
    height_hypnogram = 7
    t_range = [t / 3600 for t in basic_info["t_range"]]
    regions = ["BLA", "PL5", "vCA1"]
    for region in regions:
        target = fr[:, cluster_info.query("region==@region").index]
        target = target[:, np.argsort(target.mean(axis=0))]
        target[target == 0] = 1e-2

        c_edge = np.arange(target.shape[1] + 1) - 0.5
        height = target.shape[1] * h_per_cell
        ax = subplot_mm((x, y_stack, width, height), fig=fig)
        cm = ax.pcolormesh(tbin_edge / 3600, c_edge, target.T,
                           norm=LogNorm(vmin=1e-1, vmax=5e1), cmap="viridis")
        y_stack = y_stack + height + y_gap
        ax.set_xlim(t_range)
        ax.set_xticklabels([])
        ax.set_yticks([])
        ax.set_ylabel(region)
        box_off()

    ax = subplot_mm((x + width + gap_for_colorbar, y,
                    1.5, y_stack - y_gap - y), fig=fig)
    clim = cm.get_clim()
    c_norm = LogNorm(vmin=clim[0], vmax=clim[1])
    cbar = plt.colorbar(
        plt.cm.ScalarMappable(c_norm, cm.get_cmap()), cax=ax, orientation="vertical", label="Firing rate (Hz)"
    )
    cbar.set_label
    ax.set_ylabel("Firing rate (Hz)", rotation=-90, va="top")

    ax = subplot_mm((x, y_stack, width, height_hypnogram), fig=fig)
    pos = {"nrem": -0.5, "rem": 0.5, "wake": 1.5}
    for s in sleep_state.itertuples():
        rec = patches.Rectangle(
            (s.start_t / 3600, pos[s.state]),
            (s.end_t - s.start_t) / 3600,
            1,
            facecolor="#000000",
            edgecolor="#000000",
            linewidth=0.25,
        )
        ax.add_patch(rec)

    ax.set_xlim(t_range)
    ax.set_ylim([-0.5, 2.5])
    ax.set_xlabel("Time (h)")
    ax.set_yticks(range(3))
    ax.set_yticklabels(["NREM", "REM", "WAKE"])
    box_off()

    ax = subplot_mm([x, y, width, y_stack + height_hypnogram - y])
    ax.set_xlim(t_range)
    ax.set_ylim([0, 1])

    target = session_info[session_info.is_behavior_session]
    target = target.query('name != "baseline" & name != "context"')
    target.loc[target["name"] == "cue_and_extinction", "name"] = "extinction"
    target.loc[target["name"] ==
               "retention_of_extinction", "name"] = "retention"

    for s in target.itertuples():
        rec = patches.Rectangle(
            (s.start_t / 3600, 0),
            (s.end_t - s.start_t) / 3600,
            1,
            facecolor="none",
            edgecolor="#ff0066",
            linewidth=2,
            clip_on=False,
        )
        ax.add_patch(rec)
        ax.text(s.start_t / 3600, 1.01, s.name.replace("_",
                " ").capitalize(), color="#ff0066")

    ax.axis("off")


def get_data_r_2c():
    data_dir = data_location.get_rootdir()
    rats = data_location.get_rats()
    rat = rats[12]

    _, cos_sim, cos_p, cos_chance, params = joblib.load(
        data_dir / rat / "analyses" / (rat + "-ic_cossim.joblib"))

    _, ica_weight, * \
        _ = joblib.load(data_dir / rat / "analyses" /
                        (rat + "-ica_weight.joblib"))

    template_y = 5
    template_x1 = 1
    template_x2 = 6
    region = "PL5"
    cim_map1 = cos_sim[region][template_y][template_x1]
    cim_map2 = cos_sim[region][template_y][template_x2]
    p_map1 = cos_p[region][template_y][template_x1]
    p_map2 = cos_p[region][template_y][template_x2]

    w_map_y = np.vstack(ica_weight[template_y].query("region==@region").weight)
    w_map_x1 = np.vstack(
        ica_weight[template_x1].query("region==@region").weight)
    w_map_x2 = np.vstack(
        ica_weight[template_x2].query("region==@region").weight)

    y_idx_orig = np.arange(cim_map1.shape[0])
    x1_idx_orig = np.arange(cim_map1.shape[1])
    x2_idx_orig = np.arange(cim_map2.shape[1])
    for n in range(min(cim_map1.shape) - 1):
        am = np.unravel_index(
            np.argmax(cim_map1[n:, n:]), cim_map1[n:, n:].shape)

        y_idx = list(range(cim_map1.shape[0]))
        x1_idx = list(range(cim_map1.shape[1]))
        y_idx[am[0] + n] = n
        x1_idx[am[1] + n] = n
        y_idx[n] = am[0] + n
        x1_idx[n] = am[1] + n

        cim_map1 = cim_map1[y_idx, :]
        cim_map1 = cim_map1[:, x1_idx]
        cim_map2 = cim_map2[y_idx, :]
        p_map1 = p_map1[y_idx, :]
        p_map1 = p_map1[:, x1_idx]
        p_map2 = p_map2[y_idx, :]
        w_map_y = w_map_y[y_idx, :]
        w_map_x1 = w_map_x1[x1_idx, :]

        y_idx_orig = y_idx_orig[y_idx]
        x1_idx_orig = x1_idx_orig[x1_idx]

        if n < cim_map2.shape[1]:
            am = np.argmax(cim_map2[n, n:])
            x2_idx = list(range(cim_map2.shape[1]))
            x2_idx[am + n] = n
            x2_idx[n] = am + n
            cim_map2 = cim_map2[:, x2_idx]
            p_map2 = p_map2[:, x2_idx]
            w_map_x2 = w_map_x2[x2_idx, :]
            x2_idx_orig = x2_idx_orig[x2_idx]

    sorted_cell_idx = np.empty((0), dtype=int)
    am = np.abs(w_map_y).argmax(axis=0)
    for n in range(w_map_y.shape[0]):
        target = np.array(np.where(am == n))[0]
        target = target[np.argsort(w_map_y[n, target])[::-1]]
        sorted_cell_idx = np.hstack((sorted_cell_idx, target))

    w_map_y = w_map_y[:, sorted_cell_idx]
    w_map_x1 = w_map_x1[:, sorted_cell_idx]
    w_map_x2 = w_map_x2[:, sorted_cell_idx]

    w_map_x2[0, :] = -w_map_x2[0, :]

    return (
        cim_map1,
        cim_map2,
        p_map1,
        p_map2,
        w_map_y,
        w_map_x1,
        w_map_x2,
        cos_chance,
        region,
        rat,
        template_y,
        y_idx_orig,
        sorted_cell_idx,
    )


def plot_r_2c(fig, x, y, data, fontsize=8, targets=None, ensemble_colors=None):
    cell_height = 2
    weight_total_size = 15
    gap = 1
    width = 0.5

    cim_map1, cim_map2, p_map1, p_map2, w_map_y, w_map_x1, w_map_x2, cos_chance, region, *_ = data

    w_range = [-0.8, 0.8]
    sim_range = [0, 0.7]

    left_pos = x
    top_pos = y + weight_total_size + gap
    width = weight_total_size
    height = cim_map1.shape[0] * cell_height
    ax = subplot_mm([left_pos, top_pos, width, height], fig=fig)

    ax.pcolormesh(w_map_y, cmap=plt.cm.bwr, vmax=w_range[1], vmin=w_range[0])
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.set_ylabel("Extinction-\nensembles", labelpad=0, fontsize=fontsize)
    ax.set_xticks(range(10, w_map_x1.shape[1], 10))
    ax.set_xlabel("Cell ID", fontsize=fontsize)
    ax.tick_params(length=2)

    for spine in ax.spines.values():
        lw = spine.get_linewidth()
        spine.set_position(("outward", lw / 2))

    if targets is not None:
        print(targets)
        for n in range(len(targets)):
            arrow_color = ensemble_colors[n]
            arrow = patches.FancyArrow(
                x=-4.5,
                y=targets[n] + 0.5,
                dx=3,
                dy=0,
                width=0.05,
                head_width=0.3,
                head_length=1.5,
                color=arrow_color,
                length_includes_head=True,
                clip_on=False,
            )
            ax.add_patch(arrow)

    left_pos = x + weight_total_size + gap
    top_pos = y
    w = cim_map1.shape[1] * cell_height
    height = weight_total_size
    ax = subplot_mm([left_pos, top_pos, w, height], fig=fig)
    ax.pcolormesh(w_map_x1.T, cmap=plt.cm.bwr,
                  vmax=w_range[1], vmin=w_range[0])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Conditioning-\nensembles", fontsize=fontsize)
    ax.set_yticks(range(10, w_map_x1.shape[1], 10))
    ax.set_ylabel("Cell ID", fontsize=fontsize)
    ax.tick_params(length=2)
    for spine in ax.spines.values():
        lw = spine.get_linewidth()
        spine.set_position(("outward", lw / 2))

    left_pos = x + weight_total_size + gap
    top_pos = y + weight_total_size + gap
    height = cim_map1.shape[0] * cell_height
    w = cim_map1.shape[1] * cell_height
    ax = subplot_mm([left_pos, top_pos, w, height], fig=fig)
    ax.pcolormesh(cim_map1, cmap=plt.cm.inferno,
                  vmax=sim_range[1], vmin=sim_range[0])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        lw = spine.get_linewidth()
        spine.set_position(("outward", lw / 2))

    for sig_pos in np.array(np.where((p_map1 < 0.01) & (cim_map1 > np.median(cos_chance[region])))).T:
        ax.text(*(sig_pos[::-1] + [0.55, 0.8]), "**",
                ha="center", va="center", fontsize=fontsize)

    left_pos = x + weight_total_size + gap + \
        cim_map1.shape[1] * cell_height + gap
    top_pos = y
    w = cim_map2.shape[1] * cell_height
    height = weight_total_size
    ax = subplot_mm([left_pos, top_pos, w, height], fig=fig)
    ax.pcolormesh(w_map_x2.T, cmap=plt.cm.bwr,
                  vmax=w_range[1], vmin=w_range[0])
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.set_xticks([])
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Retention-\nensembles", fontsize=fontsize)
    for spine in ax.spines.values():
        lw = spine.get_linewidth()
        spine.set_position(("outward", lw / 2))

    left_pos = x + weight_total_size + gap + \
        cim_map1.shape[1] * cell_height + gap
    top_pos = y + weight_total_size + gap
    height = cim_map2.shape[0] * cell_height
    w = cim_map2.shape[1] * cell_height
    ax = subplot_mm([left_pos, top_pos, w, height], fig=fig)
    ax.pcolormesh(cim_map2, cmap=plt.cm.inferno,
                  vmax=sim_range[1], vmin=sim_range[0])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        lw = spine.get_linewidth()
        spine.set_position(("outward", lw / 2))

    for sig_pos in np.array(np.where((p_map2 < 0.01) & (cim_map2 > np.median(cos_chance[region])))).T:
        ax.text(*(sig_pos[::-1] + [0.55, 0.8]), "**",
                ha="center", va="center", fontsize=fontsize)

    left_pos = x + weight_total_size + \
        (cim_map1.shape[1] + cim_map2.shape[1]) * cell_height + gap * 3
    top_pos = y + weight_total_size + gap
    height = cim_map2.shape[0] * cell_height
    w = 1.5
    ax = subplot_mm([left_pos, top_pos, w, height], fig=fig)
    val = np.linspace(*sim_range, 256)
    step = np.diff(val).mean()
    edge = np.hstack((val, val[-1] + step / 2)) - step / 2
    [xx, yy] = np.meshgrid([0, 1], edge)
    val = val.reshape((-1, 1))
    ax.pcolormesh(xx, yy, val, cmap=plt.cm.inferno)
    ax.yaxis.set_label_position("right")
    ax.yaxis.set_ticks_position("right")
    ax.set_xticks([])
    ax.set_ylabel("Absolute\ncosine similarity", rotation=-
                  90, va="bottom", fontsize=fontsize)
    ax.tick_params(length=2)
    ax.collections[0].set_edgecolor("face")
    for spine in ax.spines.values():
        lw = spine.get_linewidth()
        spine.set_position(("outward", lw / 2))

    top_pos = y
    height = weight_total_size
    ax = subplot_mm([left_pos, top_pos, w, height], fig=fig)
    val = np.linspace(*w_range, 256)
    step = np.diff(val).mean()
    edge = np.hstack((val, val[-1] + step / 2)) - step / 2
    [xx, yy] = np.meshgrid([0, 1], edge)
    val = val.reshape((-1, 1))
    ax.pcolormesh(xx, yy, val, cmap=plt.cm.bwr)
    ax.yaxis.set_label_position("right")
    ax.yaxis.set_ticks_position("right")
    ax.set_xticks([])
    ax.set_ylabel("Weight", rotation=-90, va="bottom", fontsize=fontsize)
    ax.tick_params(length=2)
    ax.collections[0].set_edgecolor("face")
    for spine in ax.spines.values():
        lw = spine.get_linewidth()
        spine.set_position(("outward", lw / 2))


def get_data_r_2b(data):
    *_, region, rat, template_y, y_idx_orig, sorted_cell_idx = data

    data_dir = data_location.get_rootdir()

    _, ica_weight, * \
        _ = joblib.load(data_dir / rat / "analyses" /
                        (rat + "-ica_weight.joblib"))

    _, spikes, cluster_info, * \
        _ = joblib.load(data_dir / rat / (rat + "-ok_spikes.joblib"))

    _, react_strength, react_param = joblib.load(
        data_dir / rat / "analyses" /
        (rat + "-ica_react_strength-cue_and_extinction-ext.joblib")
    )

    react_time = (
        np.arange(react_strength.shape[0]) + 0.5) * react_param["tbin_size"]

    rev_sorted_cell_idx = sorted_cell_idx[::-1]
    weight_vectors = ica_weight[template_y]
    ensemble_id = weight_vectors.index[weight_vectors["region"] == region].to_numpy()[
        y_idx_orig]

    weight = weight_vectors.loc[ensemble_id, "weight"].values
    weight = [x[rev_sorted_cell_idx] for x in weight]
    cell_ids_orig = np.array((weight_vectors.loc[ensemble_id, "cell_id"].values)[0])[
        rev_sorted_cell_idx]

    subset = spikes[spikes["cluster"].isin(cell_ids_orig)]
    spk = subset["spiketime"].values
    clu = subset["cluster"].values

    mapping = {cell_id: idx for idx, cell_id in enumerate(cell_ids_orig)}
    clu = np.array([mapping[val] for val in clu])

    return react_strength, react_time, ensemble_id, weight, clu, spk, cell_ids_orig


def plot_r_2b(
    fig,
    x,
    y,
    data,
    targets=[0, 8],
    fontsize=8,
    ensemble_colors=np.array(["#4CAF50", "#F44336", "#555555"]),
    t_start=36393,
    dur=3,
):
    raster_width = 70
    height = 28
    weight_width = 10
    ensemble_height = 5

    t_end = t_start + dur
    targets = np.array(targets)

    react_strength, react_time, ensemble_id, weight, clu, spk, cell_ids_orig = data

    col_idx = 2 * np.zeros_like(cell_ids_orig)
    z_scored_weight = [(x - x.mean()) / x.std() for x in weight]
    contribute = np.zeros_like(cell_ids_orig)
    for n, target in enumerate(targets):
        contribute[z_scored_weight[target] > 2] += 2**n
    col_idx[contribute == 0] = 2
    col_idx[contribute == 1] = 0
    col_idx[contribute == 2] = 1
    target_react = react_strength[:, ensemble_id[targets]]

    ax = subplot_mm([x, y + ensemble_height, raster_width, height], fig=fig)

    ax.set_xlim([t_start, t_end])
    t_start = t_start - 0.04
    t_end = t_end + 0.04

    target_react = target_react[(react_time > t_start)
                                & (react_time < t_end), :]
    target_react_time = react_time[(
        react_time > t_start) & (react_time < t_end)]
    peak_t = []
    rect_bottom = []
    rect_top = []
    for n in range(len(targets)):
        contributing_cells = np.where([(x >> n) & 1 for x in contribute])[0]
        contributing_idx_min = contributing_cells.min()
        contributing_idx_max = contributing_cells.max()
        peaks = find_peaks(target_react[:, n], height=5)
        for peak in peaks[0]:
            peak_t.append(target_react_time[peak])
            rect_bottom.append(contributing_idx_min - 0.5)
            rect_top.append(contributing_idx_max + 0.5)

    y_val = clu[(spk > t_start) & (spk < t_end)]
    x_val = spk[(spk > t_start) & (spk < t_end)]

    ax.scatter(x_val, y_val, c=ensemble_colors[col_idx[y_val]], s=1, zorder=5)

    for n in range(len(peak_t)):
        ax.add_patch(
            patches.Rectangle(
                (peak_t[n] - 0.02, rect_bottom[n]),
                0.04,
                rect_top[n] - rect_bottom[n],
                fill=False,
                edgecolor="black",
                lw=0.5,
                zorder=1,
            )
        )

    y_range = list(ax.get_ylim())
    y_range[1] = len(cell_ids_orig) + 0.5
    ax.set_ylim(y_range)
    x_range = ax.get_xlim()
    ax.set_axis_off()

    ax = subplot_mm([x + raster_width, y + ensemble_height,
                    weight_width, height], fig=fig)
    gap = 0.1
    ax.plot([0, 0], y_range, "k-", lw=1)
    for n, target in enumerate(targets):
        sig_color = ensemble_colors[n]
        ns_color = color_preset.lighten_color(sig_color, 0.8)
        for m in range(len(weight[target])):
            if (contribute[m] >> n) & 1 == 1:
                col = sig_color
            else:
                col = ns_color

            ax.plot([0, weight[target][m]], [m + 2 * (n - 0.5) * gap,
                    m + 2 * (n - 0.5) * gap], color=col, lw=0.75)
            ax.scatter(weight[target][m], m + 2 * (n - 0.5) * gap, 2, c=col)
    ax.set_ylim(y_range)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.set_yticks([])
    ax.set_xlabel("Weight")

    ax = subplot_mm([x, y, raster_width, ensemble_height], fig=fig)

    for n in range(len(targets)):
        ax.plot(target_react_time,
                target_react[:, n] - n * 5, "-", color=ensemble_colors[n], lw=0.75)

    y_range = ax.get_ylim()
    bar_left = np.array(x_range) @ np.array([0.9, 0.1])
    bar_bottom = np.array(y_range) @ np.array([0.55, 0.45])
    ax.plot(bar_left + np.array([0, dur / 10]), [bar_bottom, bar_bottom], "k-")
    ax.text(bar_left + dur / 20, bar_bottom + 3,
            f"{dur * 100:.0f} ms", ha="center", va="bottom")

    bar_left = np.array(x_range) @ np.array([0.93, 0.07])
    bar_bottom = np.array(y_range) @ np.array([0.5, 0.5])
    ax.plot([bar_left, bar_left], bar_bottom + np.array([0, 10]), "k-")
    ax.text(bar_left - 0.04, bar_bottom + 5, "10 z", ha="right", va="center")
    ax.set_xlim(x_range)
    ax.set_axis_off()


def get_data_r_2d():
    data_dir = data_location.get_rootdir()
    rats = data_location.get_rats()
    rat = rats[12]
    region = "PL5"
    n_shuffle = 10000
    dims = [2, 3, 5, 10, 30, 50, 100]

    _, cos_sim, cos_p, cos_chance, params = joblib.load(
        data_dir / rat / "analyses" / (rat + "-ic_cossim.joblib"))
    _, ica_weight, * \
        _ = joblib.load(data_dir / rat / "analyses" /
                        (rat + "-ica_weight.joblib"))

    temp = []
    for n in range(len(ica_weight)):
        temp.append(np.vstack(ica_weight[n].query(
            "region==@region")["weight"].to_numpy()))

    weight_pool = np.vstack(temp)

    c_cnt = {}
    c_edge = np.linspace(0, 1, 201, endpoint=True)
    c_bin = (c_edge[:-1] + c_edge[1:]) / 2
    np.random.seed(1)
    for d in dims:
        x = 2 * np.random.rand(n_shuffle, d) - 1
        y = 2 * np.random.rand(n_shuffle, d) - 1

        c = (x * y).sum(axis=1) / (x**2).sum(axis=1) ** 0.5 / \
            (y**2).sum(axis=1) ** 0.5

        c_cnt[d], _ = np.histogram(np.abs(c), bins=c_edge)

    def cs(a, b):
        return np.abs(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    n_weight = weight_pool.shape[0]
    n_cell = weight_pool.shape[1]
    rng = np.random.default_rng()

    null_cs = np.zeros(n_shuffle)

    for x in range(n_shuffle):
        idx = rng.choice(n_weight, size=2, replace=False)
        null_cs[x] = cs(rng.permutation(weight_pool[idx[0], :]),
                        rng.permutation(weight_pool[idx[1], :]))

    null_cs = np.sort(null_cs)[::-1]
    null_dist, _ = np.histogram(null_cs, bins=c_edge)

    null_th = null_cs[math.floor(n_shuffle * 0.01)]

    real_cnt = {}

    real_cnt[1, 5], _ = np.histogram(
        cos_sim[region][1][5].reshape(-1), bins=c_edge)
    real_cnt[5, 6], _ = np.histogram(
        cos_sim[region][5][6].reshape(-1), bins=c_edge)

    return c_cnt, c_bin, null_dist, null_th, real_cnt, n_shuffle, n_cell


def plot_r_2d(fig, x, y, data, fontsize=8):
    width = 28
    height = 28
    gap_y = 20

    c_cnt, c_bin, null_dist, null_th, real_cnt, n_shuffle, n_cell = data

    ax = subplot_mm([x, y, width, height], fig=fig)
    cmap = cm.get_cmap("viridis", len(c_cnt))
    for n, (k, v) in enumerate(c_cnt.items()):
        ax.plot(c_bin, np.cumsum(v / n_shuffle * 100), label=k, color=cmap(n))
    ld = ax.legend(
        ncol=2, bbox_to_anchor=[1.05, 0.95], loc="upper left", borderaxespad=0, frameon=False, fontsize=fontsize
    )
    ld.set_title("Dimension")
    ld.get_title().set_fontsize(fontsize)
    ax.set_xticks(np.arange(0, 1.5, 0.5))

    ax.set_ylabel("Cumulative fraction\nof vector pairs (%)")
    ax.set_xlabel("Absolute cosine similarity")
    box_off()
    ax.set_title("Random vectors", fontsize=fontsize)
    ax = subplot_mm([x, y + height + gap_y, width, height], fig=fig)

    ax.plot(null_th * np.ones(2), [0, 99.5], color="#000000", label="")
    ax.plot(c_bin, np.cumsum(null_dist / n_shuffle * 100),
            label=f"Shuffle\n(Dimension = {n_cell})", color=cmap(5))
    ax.plot(
        c_bin,
        np.cumsum(real_cnt[1, 5] / real_cnt[1, 5].sum() * 100),
        label="Conditioning\nvs Extinction",
        color="#ec932b",
    )
    ax.plot(
        c_bin, np.cumsum(real_cnt[5, 6] / real_cnt[5, 6].sum() * 100), label="Extinction\nvs Retention", color="#f02e97"
    )
    ax.text(null_th + 0.025, 80, "99th percentile", fontsize=fontsize)

    ld = ax.legend(
        ncol=1, bbox_to_anchor=[1.05, 0.95], loc="upper left", borderaxespad=0, frameon=False, fontsize=fontsize
    )

    ax.set_xticks(np.arange(0, 1.5, 0.5))

    ax.set_ylabel("Cumulative fraction\nof ensemble pairs (%)")
    ax.set_xlabel("Absolute cosine similarity")
    ax.set_title("Actual data", fontsize=fontsize)
    box_off()


data_r_2a = get_data_r_2a()
data_r_2c = get_data_r_2c()
data_r_2b = get_data_r_2b(data_r_2c)
data_r_2d = get_data_r_2d()

fontsize = 7
panel_fontsize = 9
plt.rcParams["font.size"] = fontsize
fig_2 = fig_mm([174, 145])


x = 10
y = 3
plot_r_2a(fig_2, x, y, data_r_2a)
text_mm((x - 6, y), "A", fontsize=panel_fontsize, weight="bold", fig=fig_2)

targets = [0, 1]
t_start = 38493.3
dur = 2.5
ensemble_colors = np.array(["#4CAF50", "#F44336", "#555555"])

x = 10
y = 56
plot_r_2b(fig_2, x, y, data_r_2b, targets=targets, t_start=t_start,
          dur=dur, ensemble_colors=ensemble_colors)
text_mm((x - 6, y + 2), "B", fontsize=panel_fontsize, weight="bold", fig=fig_2)

x = 10
y = 100
plot_r_2c(fig_2, x, y, data_r_2c, targets=targets,
          ensemble_colors=ensemble_colors, fontsize=fontsize)
text_mm((x - 6, y - 2), "C", fontsize=panel_fontsize, weight="bold", fig=fig_2)

x = 115
y = 60
plot_r_2d(fig_2, x, y, data_r_2d, fontsize=fontsize)
text_mm((x - 15, y - 2), "D", fontsize=panel_fontsize, weight="bold", fig=fig_2)

plt.show()
fig_dir = Path("~/Dropbox/coact_stability_paper/figures").expanduser()
stats_dir = Path("~/Dropbox/coact_stability_paper/stats").expanduser()

if not fig_dir.exists():
    fig_dir.mkdir(parents=True)
fig_2.savefig(fig_dir / f"fig_2_{date.today().strftime('%Y_%m%d')}.pdf")
