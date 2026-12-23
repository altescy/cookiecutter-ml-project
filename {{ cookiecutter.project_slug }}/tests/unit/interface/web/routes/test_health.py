import asyncio
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

from {{ cookiecutter.__package_name }}.interface.web.routes.health import ready


def test_not_ready_without_predictor() -> None:
    request = Mock()
    del request.app.state.container
    with pytest.raises(HTTPException) as exc:
        asyncio.run(ready(request))
    assert exc.value.status_code == 503
