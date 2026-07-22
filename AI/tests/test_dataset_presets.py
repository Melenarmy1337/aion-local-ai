from aion.dataset_presets import DATASET_PRESETS


def test_dataset_presets_cover_large_gui_catalog() -> None:
    assert len(DATASET_PRESETS) >= 100
    assert len({preset.label for preset in DATASET_PRESETS}) == len(DATASET_PRESETS)
    assert len({preset.output for preset in DATASET_PRESETS}) == len(DATASET_PRESETS)


def test_dataset_presets_have_download_fields() -> None:
    for preset in DATASET_PRESETS:
        assert preset.dataset
        assert preset.split
        assert preset.output.startswith("data/")
        assert preset.description
