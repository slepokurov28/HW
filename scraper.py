import re
import time
from datetime import datetime
from pathlib import Path
from urllib.robotparser import RobotFileParser

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

URL = "https://de.wikipedia.org/wiki/Liste_der_gr%C3%B6%C3%9Ften_Seen"
ROBOTS = "https://de.wikipedia.org/robots.txt"
AGENT = "LakeStudyBot/1.0 (student geography project)"
CSV = Path(__file__).parent / "data" / "lakes_raw.csv"


def download(url):
    response = requests.get(url, headers={"User-Agent": AGENT}, timeout=30)
    response.raise_for_status()
    response.encoding = "utf-8"
    return response.text


def number(text):
    text = text.replace("−", "-").replace(".", "").replace(",", ".")
    text = re.sub(r"\s+", "", text)
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group()) if match else np.nan


def continent(name, countries):
    if name == "Kaspisches Meer":
        return "Европа и Азия"
    if name in ["Baikalsee", "Taimyrsee", "Chankasee"]:
        return "Азия"
    if name in ["Ladogasee", "Onegasee", "Peipussee", "Beloje Ozero"]:
        return "Европа"

    groups = {
        "Северная Америка": ["USA", "Kanada", "Mexiko", "Nicaragua"],
        "Южная Америка": ["Bolivien", "Peru", "Chile", "Argentinien"],
        "Европа": ["Schweden", "Finnland", "Estland"],
        "Азия": ["Kasachstan", "Iran", "Kirgisistan", "China", "Türkei",
                 "Usbekistan", "Mongolei", "Armenien", "Indonesien"],
        "Африка": ["Kenia", "Tansania", "Uganda", "Kongo", "Sambia",
                   "Burundi", "Malawi", "Mosambik", "Äthiopien", "Ruanda"],
        "Антарктида": ["Antarktis"]
    }
    for region, words in groups.items():
        if any(word in countries for word in words):
            return region
    return None


def parse(html):
    soup = BeautifulSoup(html, "lxml")
    for table in soup.select("table.wikitable"):
        header = table.find("tr").get_text(" ", strip=True)
        if all(word in header for word in ["Name", "Staat", "Fläche", "Tiefe", "Höhe"]):
            break
    else:
        raise ValueError("Таблица озёр не найдена. Проверьте заголовки.")

    rows = []
    for i, tr in enumerate(table.find_all("tr"), start=1):
        if tr.find_parent("table") is not table:
            continue
        for tag in tr.select("sup, .sortkey, style"):
            tag.decompose()
        if not tr.find("td", recursive=False) or not tr.get_text(strip=True):
            continue
        cells = tr.find_all(["td", "th"], recursive=False)
        values = [" ".join(c.stripped_strings).strip() for c in cells]
        # Последний столбец (сток) для анализа не нужен.
        if len(values) < 8 or not values[1] or pd.isna(number(values[3])):
            raise ValueError(f"Строка {i}, ячеек {len(values)}: {values}")
        name, countries = values[1], values[2]
        rows.append({
            "lake_name": name,
            "countries": countries or None,
            "area_km2": number(values[3]),
            "max_depth_m": number(values[5]),
            "elevation_m": number(values[7]),
            "continent": continent(name, countries)
        })

    df = pd.DataFrame(rows)
    df["area_log10"] = np.log10(df["area_km2"].where(df["area_km2"] > 0))
    df["source_url"] = URL
    df["collected_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    return df


def main():
    rules = RobotFileParser()
    rules.parse(download(ROBOTS).splitlines())
    if not rules.can_fetch(AGENT, URL):
        raise PermissionError("robots.txt запрещает сбор данных")
    time.sleep(max(1, rules.crawl_delay(AGENT) or 0))

    df = parse(download(URL))
    if df["lake_name"].nunique() < 100:
        raise ValueError("Собрано меньше 100 разных названий. Проверьте таблицу.")

    CSV.parent.mkdir(exist_ok=True)
    df.to_csv(CSV, index=False, encoding="utf-8")
    check = pd.read_csv(CSV)
    pd.testing.assert_frame_equal(df, check, check_dtype=True)
    print("CSV проверен:", CSV, df.shape)


if __name__ == "__main__":
    main()