
"""Download configured NIFTY index constituent CSV files."""

import csv
import logging
import os
import tempfile
import time
from datetime import datetime
from io import BytesIO, TextIOWrapper
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
import yaml

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "indices.yaml"

DEFAULT_TIMEOUT = 15.0
DEFAULT_DELAY = 1.5

SESSION_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; CSVDownloader/1.0)",
    "Accept": "text/csv,application/octet-stream;q=0.9,*/*;q=0.8",
}


def validate_downloads(downloads: Any) -> list[dict[str, str]]:
    """Validate and normalize configured download entries."""
    if not isinstance(downloads, list) or not downloads:
        raise ValueError("'downloads' must be a non-empty list.")

    validated_downloads = []
    filenames = set()

    for index, download in enumerate(downloads, start=1):
        if not isinstance(download, dict):
            raise ValueError(
                f"Download entry {index} must be a YAML mapping."
            )

        name = download.get("name")
        url = download.get("url")
        filename = download.get("filename")

        if not all(
            isinstance(value, str) and value.strip()
            for value in (name, url, filename)
        ):
            raise ValueError(
                f"Download entry {index} must have non-empty "
                "'name', 'url', and 'filename'."
            )

        name = name.strip()
        url = url.strip()
        filename = filename.strip()

        if (
            Path(filename).name != filename
            or "/" in filename
            or "\\" in filename
        ):
            raise ValueError(
                f"Download filename must not contain a directory: {filename!r}."
            )

        if Path(filename).suffix.lower() != ".csv":
            raise ValueError(
                f"Download filename must end in '.csv': {filename!r}."
            )

        if filename.casefold() in filenames:
            raise ValueError(
                f"Duplicate download filename: {filename!r}."
            )

        parsed_url = urlparse(url)

        if (
            parsed_url.scheme not in {"http", "https"}
            or not parsed_url.netloc
            or not parsed_url.hostname
            or parsed_url.username is not None
            or parsed_url.password is not None
        ):
            raise ValueError(
                f"Download URL must be an absolute HTTP(S) URL: {url!r}."
            )

        filenames.add(filename.casefold())

        validated_downloads.append(
            {
                "name": name,
                "url": url,
                "filename": filename,
            }
        )

    return validated_downloads


def resolve_output_directory(output_directory: str, config_path: Path) -> Path:
    """Resolve the configured output directory."""
    output_path = Path(output_directory)

    if output_path.is_absolute():
        return output_path.resolve()

    return (PROJECT_ROOT / output_path).resolve()


def load_config(
    config_path: Path = DEFAULT_CONFIG,
) -> tuple[Path, float, float, list[dict[str, str]]]:
    """Load and validate downloader settings and CSV download entries."""
    try:
        with config_path.open(encoding="utf-8") as config_file:
            config: Any = yaml.safe_load(config_file)

    except (OSError, yaml.YAMLError) as error:
        raise ValueError(
            f"Unable to read configuration '{config_path}': {error}"
        ) from error

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")

    output_directory = config.get(
        "output_directory",
        "data/raw/indices",
    )

    timeout_seconds = config.get(
        "timeout_seconds",
        DEFAULT_TIMEOUT,
    )

    delay_seconds = config.get(
        "delay_seconds",
        DEFAULT_DELAY,
    )

    if (
        not isinstance(output_directory, str)
        or not output_directory.strip()
    ):
        raise ValueError(
            "'output_directory' must be a non-empty path."
        )

    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or timeout_seconds <= 0
    ):
        raise ValueError(
            "'timeout_seconds' must be a positive number."
        )

    if (
        isinstance(delay_seconds, bool)
        or not isinstance(delay_seconds, (int, float))
        or delay_seconds < 0
    ):
        raise ValueError(
            "'delay_seconds' must be a non-negative number."
        )

    downloads = validate_downloads(config.get("downloads"))

    output_path = resolve_output_directory(
        output_directory,
        config_path,
    )

    return (
        output_path,
        float(timeout_seconds),
        float(delay_seconds),
        downloads,
    )


def create_session() -> requests.Session:
    """Create a configured HTTP session."""
    session = requests.Session()
    session.headers.update(SESSION_HEADERS)
    return session


def validate_csv_response(content: bytes) -> None:
    """Validate that the response contains non-empty CSV data."""
    if not content.strip():
        raise ValueError("The server returned an empty response.")

    normalized_content = content.lstrip().lower()

    if normalized_content.startswith(
        (b"<html", b"<!doctype html", b"{", b"[")
    ):
        raise ValueError(
            "The server returned an unexpected response instead of CSV."
        )

    try:
        text_stream = TextIOWrapper(
            BytesIO(content),
            encoding="utf-8-sig",
            newline="",
        )

        reader = csv.reader(text_stream)
        header = next(reader, None)

        if not header or not any(column.strip() for column in header):
            raise ValueError(
                "The server returned an invalid CSV header."
            )

    except UnicodeDecodeError as error:
        raise ValueError(
            "The server returned content that is not valid UTF-8 CSV."
        ) from error


def download_csv(
    session: requests.Session,
    url: str,
    destination: Path,
    timeout_seconds: float,
) -> None:
    """Download a CSV response and replace the destination atomically."""
    response = session.get(
        url,
        timeout=(min(timeout_seconds, 5.0), timeout_seconds),
    )

    response.raise_for_status()

    content = response.content
    validate_csv_response(content)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)

        os.replace(temporary_path, destination)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def build_destination(
    output_directory: Path,
    filename: str,
    current_date: datetime | None = None,
) -> Path:
    """Build a destination filename with the current month and year."""
    current_date = current_date or datetime.now()

    configured_name = Path(filename)

    dated_name = (
        f"{configured_name.stem}_"
        f"{current_date:%b_%Y}"
        f"{configured_name.suffix}"
    )

    return output_directory / dated_name


def run(config_path: Path = DEFAULT_CONFIG) -> int:
    """Download every configured CSV, returning non-zero if any download fails."""
    output_directory, timeout_seconds, delay_seconds, downloads = (
        load_config(config_path)
    )

    output_directory.mkdir(parents=True, exist_ok=True)

    failures = 0

    with create_session() as session:
        for index, download in enumerate(downloads):
            destination = build_destination(
                output_directory,
                download["filename"],
            )

            try:
                download_csv(
                    session,
                    download["url"],
                    destination,
                    timeout_seconds,
                )

                LOGGER.info(
                    "Downloaded %s to %s",
                    download["name"],
                    destination,
                )

            except (
                requests.RequestException,
                OSError,
                ValueError,
            ):
                failures += 1

                LOGGER.exception(
                    "Failed to download %s from %s",
                    download["name"],
                    download["url"],
                )

            if index < len(downloads) - 1 and delay_seconds:
                time.sleep(delay_seconds)

    successful_downloads = len(downloads) - failures

    LOGGER.info(
        "Completed: %d/%d CSV files downloaded to %s",
        successful_downloads,
        len(downloads),
        output_directory,
    )

    return 1 if failures else 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    raise SystemExit(run())
