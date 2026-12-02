import unittest
from unittest.mock import patch

from uti120.shutter_handler import ShutterHandler


class ShutterHandlerTests(unittest.TestCase):
    def test_auto_enabled_flag_suppresses_and_restores_triggers(self) -> None:
        handler = ShutterHandler()
        self.assertFalse(handler.auto_enabled)
        handler._start_time = 0.0
        handler._base_fpa_nuc = 20.0
        handler._base_fpa_shutter = 20.0
        handler._last_nuc_time = 0.0
        handler._last_shutter_time = 0.0

        with patch("uti120.shutter_handler.time.time", return_value=1000.0):
            self.assertIsNone(handler.check(30.0))

            handler.auto_enabled = True
            self.assertEqual(handler.check(30.0), "nuc")


if __name__ == "__main__":
    unittest.main()
