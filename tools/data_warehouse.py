import json
from pathlib import Path

import click
from loguru import logger

from core.domain.base.nosql import NoSQLBaseDocument
from core.domain.documents import (
    ArticleDocument,
    PostDocument,
    RepositoryDocument,
    UserDocument,
)


@click.command()
@click.option(
    "--export-raw-data",
    is_flag=True,
    default=False,
    help="Whether to export your data warehouse to a JSON file.",
)
@click.option(
    "--data-dir",
    default=Path("data/data_warehouse_raw_data"),
    type=Path,
    help="Path to the directory containing data warehouse raw data JSON files.",
)
def main(export_raw_data: bool, data_dir: Path) -> None:
    if export_raw_data:
        __export(data_dir)


def __export(data_dir: Path) -> None:
    logger.info(f"Exporting data warehouse to {data_dir}...")
    data_dir.mkdir(parents=True, exist_ok=True)

    __export_data_category(data_dir, ArticleDocument)
    __export_data_category(data_dir, PostDocument)
    __export_data_category(data_dir, RepositoryDocument)
    __export_data_category(data_dir, UserDocument)


def __export_data_category(
    data_dir: Path, category_class: type[NoSQLBaseDocument]
) -> None:
    data = category_class.bulk_find()
    serialized_data = [d.to_mongo() for d in data]
    export_file = data_dir / f"{category_class.__name__}.json"

    logger.info(
        f"Exporting {len(serialized_data)} items of {category_class.__name__} to {export_file}..."
    )
    try:
        with open(export_file, "w", encoding="utf-8") as f:
            json.dump(serialized_data, f)
    except Exception as e:
        logger.error(f"Failed to export {category_class.__name__}: {e}")


if __name__ == "__main__":
    main()
