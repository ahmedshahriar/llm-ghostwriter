from datetime import datetime as dt
from typing import TypedDict
from pathlib import Path

import click
from loguru import logger

from core.settings import settings

from pipelines import (
    digital_data_etl,
    feature_engineering,
    export_artifact_to_json,
    generate_datasets,
)


class PipelineOptions(TypedDict, total=False):
    enable_cache: bool
    config_path: Path | str
    run_name: str


@click.command()
@click.option(
    "--no-cache",
    is_flag=True,
    default=False,
    help="Disable caching for the pipeline run.",
)
@click.option(
    "--etl-config-filename",
    default="digital_data_etl_jay_alammar.yaml",
    help="Filename of the ETL config file.",
)
@click.option(
    "--run-etl",
    is_flag=True,
    default=False,
    help="Whether to run the ETL pipeline.",
)
@click.option(
    "--run-export-artifact-to-json",
    is_flag=True,
    default=False,
    help="Whether to run the Artifact -> JSON pipeline",
)
@click.option(
    "--run-feature-engineering",
    is_flag=True,
    default=False,
    help="Whether to run the FE pipeline.",
)
@click.option(
    "--run-generate-instruct-datasets",
    is_flag=True,
    default=False,
    help="Whether to run the instruct dataset generation pipeline.",
)
@click.option(
    "--run-generate-preference-datasets",
    is_flag=True,
    default=False,
    help="Whether to run the preference dataset generation pipeline.",
)
def main(
    no_cache: bool = False,
    etl_config_filename: str = "digital_data_etl_jay_alammar.yaml",
    run_etl: bool = False,
    run_export_artifact_to_json: bool = False,
    run_feature_engineering: bool = False,
    run_generate_instruct_datasets: bool = False,
    run_generate_preference_datasets: bool = False,
    export_settings: bool = False,  # turn to True to export settings
) -> None:
    assert (
        run_etl
        or run_export_artifact_to_json
        or run_feature_engineering
        or run_generate_instruct_datasets
        or run_generate_preference_datasets
        or export_settings
    ), "Please specify an action to run."

    if export_settings:
        logger.info("Exporting settings to ZenML secrets.")
        settings.export()

    pipeline_args: PipelineOptions = {"enable_cache": not no_cache}
    root_dir = Path(__file__).resolve().parent.parent

    if run_etl:
        run_args_etl = {}
        pipeline_args["config_path"] = root_dir / "configs" / etl_config_filename
        assert pipeline_args["config_path"].exists(), (
            f"Config file not found: {pipeline_args['config_path']}"
        )
        pipeline_args["run_name"] = (
            f"digital_data_etl_run_{dt.now().strftime('%Y_%m_%d_%H_%M_%S')}"
        )
        logger.info(f"Running {pipeline_args}...{run_args_etl}")

        # it will parse the YAML config and pass the arguments to the digital_data_etl pipeline
        # params `user_full_name` and `links`
        digital_data_etl.with_options(**pipeline_args)(**run_args_etl)
    if run_export_artifact_to_json:
        run_args_etl = {}
        pipeline_args["config_path"] = (
            root_dir / "configs" / "export_artifact_to_json.yaml"
        )
        assert pipeline_args["config_path"].exists(), (
            f"Config file not found: {pipeline_args['config_path']}"
        )
        pipeline_args["run_name"] = (
            f"export_artifact_to_json_run_{dt.now().strftime('%Y_%m_%d_%H_%M_%S')}"
        )
        logger.info(f"Running {pipeline_args}...{run_args_etl}")
        export_artifact_to_json.with_options(**pipeline_args)(**run_args_etl)
    if run_feature_engineering:
        run_args_fe = {}
        pipeline_args["config_path"] = root_dir / "configs" / "feature_engineering.yaml"
        pipeline_args["run_name"] = (
            f"feature_engineering_run_{dt.now().strftime('%Y_%m_%d_%H_%M_%S')}"
        )
        logger.info(f"Running {pipeline_args}...{run_args_fe}")
        feature_engineering.with_options(**pipeline_args)(**run_args_fe)
    if run_generate_instruct_datasets:
        run_args_gd = {}
        pipeline_args["config_path"] = (
            root_dir / "configs" / "generate_instruct_datasets.yaml"
        )
        pipeline_args["run_name"] = (
            f"generate_instruct_datasets_run_{dt.now().strftime('%Y_%m_%d_%H_%M_%S')}"
        )
        logger.info(f"Running {pipeline_args}...{run_args_gd}")
        generate_datasets.with_options(**pipeline_args)(**run_args_gd)
    if run_generate_preference_datasets:
        run_args_gd = {}
        pipeline_args["config_path"] = (
            root_dir / "configs" / "generate_preference_datasets.yaml"
        )
        pipeline_args["run_name"] = (
            f"generate_preference_datasets_run_{dt.now().strftime('%Y_%m_%d_%H_%M_%S')}"
        )
        logger.info(f"Running {pipeline_args}...{run_args_gd}")
        # enable langchain debug
        # from langchain_core.globals import set_debug
        # set_debug(True)
        generate_datasets.with_options(**pipeline_args)(**run_args_gd)


if __name__ == "__main__":
    main()
