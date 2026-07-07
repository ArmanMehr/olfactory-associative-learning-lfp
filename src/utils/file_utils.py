import json
import pickle
import shutil
from logging import getLogger
from pathlib import Path
from typing import Any

import pandas as pd
from deepdiff import DeepDiff
from pydantic import BaseModel

from configs import get_configs

logger = getLogger(__name__)


def save_pickle(obj: Any, save_path: str | Path) -> None:
    logger.debug(f"Saving data to {save_path}")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(obj, f)
    logger.debug("Data saved successfully.")


def read_pickle(path: str | Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def delete_path(path: str | Path) -> None:
    path = Path(path)
    if not path.exists():
        logger.warning(f"Path does not exist: {path}")
        return
    if path.is_file():
        path.unlink()
        logger.debug(f"Deleted file: {path}")
    elif path.is_dir():
        shutil.rmtree(path)
        logger.debug(f"Deleted directory: {path}")


def save_json(d: dict, save_path: str | Path) -> None:
    logger.debug(f"Saving data to {save_path}")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(d, f)
    logger.debug("Data saved successfully.")


def read_json(path: str | Path) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def save_csv(df: pd.DataFrame, save_path: str | Path) -> None:
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)


def differentiate_config(path: Path | str, config: BaseModel | dict) -> bool:
    path = Path(path)
    if not path.exists():
        logger.warning("Path doesn't exist for checking config difference.")
        return True
    if isinstance(config, BaseModel):
        config_dict = config.model_dump()
    else:
        config_dict = config

    config_path = [
        p
        for p in Path(path).iterdir()
        if p.is_file() and p.name == get_configs().CONFIG_FILENAME
    ]

    if not len(config_path) > 0:
        logger.warning(
            f"No config file found in {str(path)} for checking the difference"
        )
        return True

    return bool(
        DeepDiff(
            config_dict,
            read_json(config_path[0]),
            ignore_type_in_groups=[(tuple, list)],
        )
    )
