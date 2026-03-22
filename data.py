#%%
import re
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

#%%
# ===== simple settings (change here) =====
COMPETITION = "cost-forecast-for-special-equipment"
DATA_DIR = Path("data")
DOWNLOAD_IF_MISSING = True
REFERENCE_YEAR = datetime.now().year
LOW_MEMORY = False
# ========================================


def ensure_data_files() -> None:
    required = ["train.csv", "test.csv", "sample_submission.csv"]
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if all((DATA_DIR / name).exists() for name in required):
        return

    if not DOWNLOAD_IF_MISSING:
        raise FileNotFoundError("CSV files are missing in data/. Set DOWNLOAD_IF_MISSING = True.")

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    api.competition_download_files(COMPETITION, path=str(DATA_DIR))

    zip_path = DATA_DIR / f"{COMPETITION}.zip"
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(DATA_DIR)

# год в возраст, тип и объем двигателя, числовые признаки из строк
def extract_year(value):
    if pd.isna(value):
        return None
    match = re.search(r"\d{4}", str(value))
    return float(match.group()) if match else None

# извлекает первое число из строки, удаляя пробелы и заменяя запятую на точку
def extract_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype("string")
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
        .str.extract(r"(\d+\.?\d*)", expand=False),
        errors="coerce",
    )


# Создает новые признаки на основе существующих и удаляет ненужные столбцы
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    if "Год" in result.columns:
        result["Возраст"] = REFERENCE_YEAR - result["Год"].apply(extract_year)

    if "Двигатель" in result.columns:
        result["Тип_двигателя"] = (
            result["Двигатель"].astype("string").str.extract(r"(^[^,]+)", expand=False).str.strip()
        )
        result["Объем_двигателя"] = pd.to_numeric(
            result["Двигатель"].astype("string").str.extract(r"(\d+\.?\d*)", expand=False),
            errors="coerce",
        )
    
    # извлекаем числовые признаки из строковых столбцов, если они существуют
    if "Мощность" in result.columns:
        result["Мощность"] = extract_number(result["Мощность"])
    if "Пробег" in result.columns:
        result["Пробег"] = (
            result["Пробег"]
            .astype("string")
            .str.replace(r"[^\d]", "", regex=True)
            .replace("", None)
            .astype(float)
        )
    if "Масса" in result.columns:
        result["Масса кг"] = extract_number(result["Масса"])
    if "Грузоподъемность" in result.columns:
        result["Грузоподъемность кг"] = extract_number(result["Грузоподъемность"])
    if "Длина кузова" in result.columns:
        result["Длина кузова М"] = extract_number(result["Длина кузова"])
    if "Объем ковша" in result.columns:
        result["Объем ковша м3"] = extract_number(result["Объем ковша"])
    if "Длина стрелы" in result.columns:
        result["Длина стрелы М"] = extract_number(result["Длина стрелы"])
    if "Объем кузова" in result.columns:
        result["Объем кузова м3"] = extract_number(result["Объем кузова"])
    if "Грузоподъемность стрелы" in result.columns:
        result["Грузоподъемность стрелы кг"] = extract_number(result["Грузоподъемность стрелы"])


    drop_cols = [
        "Ссылка",
        "Описание",
        "VIN",
        "Топливо",
        "Состояние",
        "Количество осей",
        "Высота подъема",
        "Привод",
        "Тип кабины",
        "Рабочая ширина",
        "Высота седла",
        "Особые отметки",
        "Рефрижератор",
        "Бренд ХОУ",
        "Высота вышки",
        "Глубина бурения",
        "Диаметр бурения",
        "Дата",
        "Масса",
        "Двигатель",
        "Год",
        "Грузоподъемность",
        "Длина кузова",
        "Объем ковша",
        "Длина стрелы",
        "Объем кузова",
        "Грузоподъемность стрелы",
    ]
    return result.drop(columns=drop_cols, errors="ignore")


ensure_data_files()

train_df = pd.read_csv(DATA_DIR / "train.csv", low_memory=LOW_MEMORY)
test_df = pd.read_csv(DATA_DIR / "test.csv", low_memory=LOW_MEMORY)
sample_submission_df = pd.read_csv(DATA_DIR / "sample_submission.csv", low_memory=LOW_MEMORY)

train_features = build_features(train_df)
test_features = build_features(test_df)
