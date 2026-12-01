import sys
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest
import requests

from src import config
from src.data.backfill_weather import backfill_weather


def _response(times, temperature):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "hourly": {
            "time": times,
            "temperature_2m": temperature,
            "relative_humidity_2m": [60] * len(times),
            "surface_pressure": [1000] * len(times),
            "wind_speed_10m": [36] * len(times),
            "wind_direction_10m": [180] * len(times),
            "cloud_cover": [40] * len(times),
        }
    }
    return response


def test_weather_backfill_is_monthly_idempotent_and_preserves_existing_values():
    features = pd.DataFrame(
        {
            "city": ["Lahore", "Lahore"],
            "timestamp": [
                "2024-01-31T13:15:00Z",
                "2024-02-01T02:45:00Z",
            ],
            "temp": [25.0, None],
        }
    )
    january = _response(["2024-01-31T13:00"], [10])
    february = _response(["2024-02-01T02:00"], [20])

    with patch(
        "src.data.backfill_weather.requests.get",
        side_effect=[january, february, january, february],
    ) as get, patch("src.data.backfill_weather.time.sleep"):
        first = backfill_weather(features, cities=[config.get_city("Lahore")])
        second = backfill_weather(first, cities=[config.get_city("Lahore")])

    assert get.call_count == 4
    assert [call.kwargs["params"]["start_date"] for call in get.call_args_list] == [
        "2024-01-31",
        "2024-02-01",
        "2024-01-31",
        "2024-02-01",
    ]
    assert first.loc[0, "temp"] == 25.0
    assert first.loc[1, "temp"] == 20
    assert first.loc[1, "wind_speed"] == pytest.approx(10)
    pd.testing.assert_frame_equal(first, second)


def test_weather_backfill_retries_http_errors():
    features = pd.DataFrame(
        {
            "city": ["Lahore"],
            "timestamp": ["2024-02-01T02:00:00Z"],
        }
    )
    failed = Mock()
    failed.raise_for_status.side_effect = requests.HTTPError("503 Service Unavailable")
    success = _response(["2024-02-01T02:00"], [20])

    with patch(
        "src.data.backfill_weather.requests.get", side_effect=[failed, success]
    ) as get, patch("src.data.backfill_weather.time.sleep") as sleep:
        result = backfill_weather(features, cities=[config.get_city("Lahore")])

    assert get.call_count == 2
    sleep.assert_called_once_with(1)
    assert result.loc[0, "temp"] == 20
