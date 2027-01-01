
import unittest

from concurrent.futures import ThreadPoolExecutor

from pydantic import ValidationError

from app.schemas.overlay import OverlayOptions
from app.services.overlay_store import OverlayStore


class TestOverlayStore(unittest.TestCase):

    def setUp(self):

        self.store = OverlayStore()

    def test_default_options(self):

        self.assertEqual(
            self.store.get(),
            OverlayOptions()
        )

    def test_custom_initial_options(self):

        options = OverlayOptions(
            enabled=False
        )

        store = OverlayStore(options)

        self.assertEqual(
            store.get(),
            options
        )

    def test_update_options(self):

        options = OverlayOptions(
            show_confidence=False
        )

        result = self.store.update(options)

        self.assertEqual(result, options)

        self.assertEqual(
            self.store.get(),
            options
        )

    def test_update_replaces_configuration(self):

        self.store.update(
            OverlayOptions(enabled=False)
        )

        self.store.update(
            OverlayOptions(show_track_id=False)
        )

        options = self.store.get()

        self.assertTrue(options.enabled)

        self.assertFalse(
            options.show_track_id
        )

    def test_previous_configuration_unchanged(self):

        previous = self.store.get()

        self.store.update(
            OverlayOptions(enabled=False)
        )

        self.assertTrue(previous.enabled)

        self.assertFalse(
            self.store.get().enabled
        )

    def test_options_are_immutable(self):

        options = self.store.get()

        with self.assertRaises(ValidationError):

            options.enabled = False

    def test_reset_options(self):

        self.store.update(
            OverlayOptions(
                enabled=False,
                show_confidence=False
            )
        )

        result = self.store.reset()

        self.assertEqual(
            result,
            OverlayOptions()
        )

        self.assertEqual(
            self.store.get(),
            OverlayOptions()
        )

    def test_default_has_visible_elements(self):

        self.assertTrue(
            self.store.get().has_visible_elements
        )

    def test_disabled_has_no_visible_elements(self):

        options = OverlayOptions(
            enabled=False
        )

        self.assertFalse(
            options.has_visible_elements
        )

    def test_all_elements_hidden(self):

        options = OverlayOptions(
            show_bounding_box=False,
            show_track_id=False,
            show_confidence=False,
            show_status=False
        )

        self.assertFalse(
            options.has_visible_elements
        )

    def test_unknown_option_rejected(self):

        with self.assertRaises(ValidationError):

            OverlayOptions(
                unknown_option=True
            )

    def test_concurrent_readers_and_writer(self):

        enabled = OverlayOptions()

        disabled = OverlayOptions(
            enabled=False,
            show_bounding_box=False,
            show_track_id=False,
            show_confidence=False,
            show_status=False
        )

        def writer():

            for _ in range(100):

                self.store.update(disabled)

                self.store.update(enabled)

        def reader():

            for _ in range(200):

                options = self.store.get()

                self.assertIn(
                    options,
                    (enabled, disabled)
                )

        with ThreadPoolExecutor(max_workers=5) as executor:

            futures = [
                executor.submit(writer)
            ]

            futures.extend(
                executor.submit(reader)
                for _ in range(4)
            )

            for future in futures:
                future.result()

        self.assertEqual(
            self.store.get(),
            enabled
        )


if __name__ == "__main__":
    unittest.main()
