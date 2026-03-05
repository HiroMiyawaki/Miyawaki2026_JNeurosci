import re
from datetime import datetime
from pathlib import Path

from my_tools.color_preset import merge_xmlx_sheets


def get_latest_sorted_xlsx_files(stats_dir):
    stats_dir = Path(stats_dir)
    xlsx_files = list(stats_dir.rglob("*.xlsx"))

    latest_files = {}
    newest_date = datetime(1900, 1, 1)
    pattern = re.compile(r"(fig_s?\d+)_(\d{4}_\d{4})\.xlsx")

    for file in xlsx_files:
        match = pattern.match(file.name)
        if match:
            key = match.group(1)
            date_str = match.group(2)
            file_date = datetime.strptime(date_str, "%Y_%m%d")

            if key not in latest_files or file_date > latest_files[key][1]:
                latest_files[key] = (file, file_date)

                if file_date > newest_date:
                    newest_date = file_date

    def custom_sort_key(key):
        match = re.match(r"fig_?(s?)(\d+)", key)
        if match:
            is_s = match.group(1) == "s"
            number = int(match.group(2))
            return (is_s, number)
        return (True, float("inf"))

    sorted_keys = sorted(latest_files.keys(), key=custom_sort_key)
    sorted_files = [latest_files[key][0] for key in sorted_keys]

    return sorted_files, newest_date


stats_dir = Path("~/Dropbox/coact_stability_paper/stats/").expanduser()
latest_sorted_files, newest_date = get_latest_sorted_xlsx_files(stats_dir)

output_file = Path(
    f"~/Dropbox/coact_stability_paper/dataset_s1_{newest_date.strftime('%Y_%m%d')}.xlsx").expanduser()
merge_xmlx_sheets(latest_sorted_files, output_file)
