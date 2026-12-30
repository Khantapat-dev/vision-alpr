
import unittest

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

from app.schemas.recognition_control import (
    RecognitionStatusResponse
)


class TestApplicationLifespan(unittest.TestCase):

    @patch("app.main.RecognitionManager")
    def test_manager_initialized_on_startup(
        self,
        manager_class
    ):

        manager = manager_class.return_value

        manager.get_status.return_value = (
            RecognitionStatusResponse()
        )

        manager.shutdown.return_value = True

        with TestClient(app) as client:

            manager_class.assert_called_once_with()

            self.assertIs(
                app.state.recognition_manager,
                manager
            )

            response = client.get(
                "/api/v1/recognition/status"
            )

            self.assertEqual(
                response.status_code,
                200
            )

            self.assertEqual(
                response.json()["status"],
                "idle"
            )

            manager.shutdown.assert_not_called()

    @patch("app.main.RecognitionManager")
    def test_manager_shutdown_on_exit(
        self,
        manager_class
    ):

        manager = manager_class.return_value

        manager.shutdown.return_value = True

        with TestClient(app):

            manager.shutdown.assert_not_called()

        manager.shutdown.assert_called_once_with(
            timeout=15.0
        )

    @patch("app.main.RecognitionManager")
    def test_shutdown_timeout_is_logged(
        self,
        manager_class
    ):

        manager = manager_class.return_value

        manager.shutdown.return_value = False

        with self.assertLogs(
            "app.main",
            level="WARNING"
        ) as logs:

            with TestClient(app):

                pass

        manager.shutdown.assert_called_once_with(
            timeout=15.0
        )

        self.assertTrue(
            any(
                "Recognition worker did not stop"
                in message
                for message in logs.output
            )
        )


if __name__ == "__main__":

    unittest.main()
