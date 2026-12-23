from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from services.model_adapters import registry


TRIALS = [
    {"name": "dfds_efficientnet_b2", "adapter": "services.model_adapters.dfds_efficientnet:DFDSEfficientNetB2Adapter"},
    {"name": "gend_dinov3_l", "adapter": "services.model_adapters.gend_dinov3_l:GenDDinov3LAdapter"},
    {"name": "detectra_v3_full_image_ai", "adapter": "services.model_adapters.detectra_full_image:DetectraFullImageAdapter"},
]


class TrialRegistryTests(unittest.TestCase):
    def setUp(self):
        registry.get_deepfake_adapter.cache_clear()
        registry._get_trial_adapter.cache_clear()

    def tearDown(self):
        registry.get_deepfake_adapter.cache_clear()
        registry._get_trial_adapter.cache_clear()

    def test_trial_names_replace_unconfigured_active_model_in_selector(self):
        settings = SimpleNamespace(deepfake_models=[], active_model="dinov2_frequency", deepfake_trial_models=TRIALS)
        with patch("config.get_settings", return_value=settings):
            self.assertEqual(registry.get_configured_deepfake_detector_names(), [
                "dfds_efficientnet_b2", "gend_dinov3_l", "detectra_v3_full_image_ai",
            ])

    def test_named_trial_loads_only_the_requested_adapter(self):
        settings = SimpleNamespace(deepfake_models=[], active_model="dinov2_frequency", deepfake_trial_models=TRIALS)
        sentinel = object()
        with patch("config.get_settings", return_value=settings), \
             patch.object(registry, "_get_deepfake_branch_adapter", return_value=SimpleNamespace(members=[])) as branch, \
             patch.object(registry, "_load", return_value=sentinel) as load:
            result = registry.get_deepfake_adapter("gend_dinov3_l")
        self.assertIs(result, sentinel)
        branch.assert_not_called()
        load.assert_called_once_with(
            "services.model_adapters.gend_dinov3_l:GenDDinov3LAdapter", {}
        )

    def test_unknown_trial_is_rejected(self):
        settings = SimpleNamespace(deepfake_models=[], active_model="dinov2_frequency", deepfake_trial_models=TRIALS)
        with patch("config.get_settings", return_value=settings), \
             patch.object(registry, "_get_deepfake_branch_adapter", return_value=SimpleNamespace(members=[])):
            with self.assertRaisesRegex(ValueError, "Unknown Deepfake detector"):
                registry.get_deepfake_adapter("not-configured")


if __name__ == "__main__":
    unittest.main()
