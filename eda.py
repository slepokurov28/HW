from contextlib import redirect_stdout
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE = Path(__file__).parent
PLOTS = BASE / "plots"


def save(name, title, x, y):
    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.tight_layout()
    plt.savefig(PLOTS / name, dpi=150)
    plt.close()


def analyze():
    PLOTS.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.figsize"] = (9, 5)
    df = pd.read_csv(BASE / "data" / "lakes_raw.csv", parse_dates=["collected_at"])
    df["continent"] = df["continent"].astype("category")

    #Осмотр
    print("Размер:", df.shape)
    print(df.head().to_string(index=False))
    df.info()

    #Качество данных
    print(pd.DataFrame({
        "Пропуски": df.isna().sum(),
        "Доля, %": (100 * df.isna().mean()).round(2)
    }))
    print("Полные повторы:", df.duplicated().sum())
    print("Повторы названий:", df["lake_name"].duplicated().sum())
    print("Постоянные столбцы:", df.columns[df.nunique() == 1].tolist())
    for col in ["area_km2", "max_depth_m"]:
        bad = df[col] <= 0
        print(col, "неположительных значений:", bad.sum())
        df.loc[bad, col] = float("nan")
    # Высота мб <0
    print("Пропуски исключаются только из расчётов, где нужно это поле.")

    #Статистика
    nums = ["area_km2", "max_depth_m", "elevation_m", "area_log10"]
    stats = df[nums].describe().T
    stats["skew"] = df[nums].skew()
    print(stats.round(2).to_string())
    print(df[["lake_name", "countries", "continent"]].describe())
    print(df["continent"].value_counts())

    #Распределения
    area = df["area_km2"]
    sns.boxplot(x=area)
    save("area_outliers_boxplot.png", "Разброс площадей", "Площадь, км²", "")

    #Выбросы
    q1, q3 = area.quantile([0.25, 0.75])
    iqr = q3 - q1
    out = (area < q1 - 1.5 * iqr) | (area > q3 + 1.5 * iqr)
    z = (area - area.mean()) / area.std()
    for rule, mask in [("IQR", out), ("|Z| > 3", z.abs() > 3)]:
        print(rule, "выбросов:", mask.sum())
        print(df.loc[mask, ["lake_name", "area_km2"]].to_string(index=False))
    print("Крупнейшие озёра оставлены")

    #Связи признаков
    cols = ["area_km2", "max_depth_m", "elevation_m"]
    corr = df[cols].corr(method="spearman")
    print("Спирмен:", corr.round(3), sep="\n")
    pairs = df.dropna(subset=cols[:2])
    print("Пар площадь и глубина:", len(pairs))
    sns.scatterplot(data=pairs, x="area_km2", y="max_depth_m")
    plt.xscale("log")
    plt.yscale("log")
    save("area_depth_scatter_log.png", "Площадь и глубина • логарифмические шкалы",
         "Площадь, км²", "Максимальная глубина, м")

    groups = df.groupby("continent", observed=True)[cols].agg(["count", "mean", "median"])
    print(groups.round(2).to_string())
    sns.boxplot(data=df, x="area_km2", y="continent")
    plt.xscale("log")
    save("continent_area_boxplot.png", "Площади по континентам",
         "Площадь, км² (логарифмическая шкала)", "Континент")

    # Две дополнительные гипотезы. Сравниваем только известные значения.
    high = df["elevation_m"] > 1000
    low = df["elevation_m"] <= 1000
    print(pd.crosstab(df["continent"], df["elevation_m"].dropna() > 1000))
    for col, title in [("max_depth_m", "Выше 1000 м медианная глубина больше"),
                       ("area_km2", "Выше 1000 м медианная площадь меньше")]:
        a = df.loc[high, col].dropna()
        b = df.loc[low, col].dropna()
        print(title, col)
        if a.empty or b.empty:
            print("Недостаточно данных")
            continue
        print(f"> 1000 м: {a.median():.2f} (n={len(a)})")
        print(f"≤ 1000 м: {b.median():.2f} (n={len(b)})")
        ok = a.median() > b.median() if col == "max_depth_m" else a.median() < b.median()
        print("В выборке подтверждается" if ok else "В выборке не подтверждается")


if __name__ == "__main__":
    with open(BASE / "eda_results.txt", "w", encoding="utf-8") as file:
        with redirect_stdout(file):
            analyze()
    print("check")

