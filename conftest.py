"""Global pytest options."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--skip-infra",
        action="store_true",
        default=False,
        help="Downgrade unreachable-infra health-test failures to skips (dev without `make up`).",
    )
