"""
Tests for `BatchData`.

The filtering behaviour itself is covered in `test_data_object.py`; what
matters here is that each filter set is independent, and that the leading
index argument accepts what it should and rejects what it should not.
"""
import json

import numpy as np
import pytest

class TestConstruction:
    """Creating a batch and inspecting it before anything is calculated."""

    @pytest.mark.parametrize("n_filter_sets", [1, 2, 5])
    def test_len_is_the_number_of_filter_sets(self, make_batch, n_filter_sets):
        assert len(make_batch(n_filter_sets)) == n_filter_sets

    def test_repr_describes_every_filter_set(self, make_batch):
        text = repr(make_batch(3))

        for index in range(3):
            assert f"Filter set {index}" in text

class TestIndexing:
    """Test indexing."""

    def test_filter_index(self, make_batch, mock):
        """Test indexing with a number only adds to one filter set."""
        batch = make_batch(3)
        batch.add_time_filter(1, "window", 1.0, 2.0)
        batch.calculate()
        histograms = batch.get_histogram("all")

        np.testing.assert_array_equal(histograms[0], mock.expected_hist())
        np.testing.assert_array_equal(histograms[1], mock.expected_hist(frames=(1, 2)))
        np.testing.assert_array_equal(histograms[2], mock.expected_hist())

    def test_filter_all(self, make_batch, mock):
        """Test indexing with 'all' adds to all filter sets."""
        batch = make_batch(3)
        batch.add_time_filter('all', "window", 1.0, 2.0)
        batch.calculate()
        histograms = batch.get_histogram("all")

        np.testing.assert_array_equal(histograms[0], mock.expected_hist(frames=(1, 2)))
        np.testing.assert_array_equal(histograms[1], mock.expected_hist(frames=(1, 2)))
        np.testing.assert_array_equal(histograms[2], mock.expected_hist(frames=(1, 2)))


@pytest.fixture
def filter_file(tmp_path):
    """Path for a filter file this test will write, as a `str` for the API."""
    return str(tmp_path / "filters.json")


class TestSaveFilters:
    """What `save_filters` writes, and what it refuses to write."""

    def test_the_file_holds_the_filters_binning_and_label(
        self, make_batch, mock, filter_file
    ):
        """Test that the saved file holds the filters, binning and label."""
        batch = make_batch(1)
        batch.add_time_filter(0, "window", 1.0, 2.0)
        batch.set_label(0, "my_favourite")
        batch.save_filters(0, filter_file)

        with open(filter_file) as file:
            saved = json.load(file)

        assert saved["filters"]["time_filters"] == {
            "window": {"start": 1.0, "end": 2.0}
        }
        assert saved["hist_settings"]["n_bins"] == mock.hist_bins
        assert saved["label"] == "my_favourite"

    def test_saving_all_holds_one_entry_per_filter_set(self, make_batch, filter_file):
        """Test that saving 'all' writes one entry per filter set."""
        batch = make_batch(3)
        batch.set_label(1, "second")
        batch.save_filters("all", filter_file)

        with open(filter_file) as file:
            saved = json.load(file)

        assert len(saved["filters"]) == 3
        assert len(saved["hist_settings"]) == 3
        assert saved["labels"] == [None, "second", None]

    def test_extras_reach_the_file_unchanged(self, make_batch, filter_file):
        """Test that extras reach the file unchanged, as their writer left them."""
        extras = {"colour": "red", "n": 3, "nested": {"points": [1, 2]}}
        make_batch(1).save_filters(0, filter_file, extras=extras)

        with open(filter_file) as file:
            assert json.load(file)["extras"] == extras

    def test_extras_are_optional(self, make_batch, filter_file):
        """Test that saving without extras writes a null in their place."""
        make_batch(1).save_filters(0, filter_file)

        with open(filter_file) as file:
            assert json.load(file)["extras"] is None

    def test_extras_are_saved_alongside_all_filter_sets(self, make_batch, filter_file):
        """Test that extras are saved when saving 'all' too."""
        make_batch(2).save_filters("all", filter_file, extras={"gui": True})

        with open(filter_file) as file:
            assert json.load(file)["extras"] == {"gui": True}

    def test_extras_must_be_a_dict(self, make_batch, filter_file):
        """Test that extras that are not a dict are rejected."""
        with pytest.raises(TypeError):
            make_batch(1).save_filters(0, filter_file, extras=[1, 2])

    def test_saving_an_out_of_range_index_raises(self, make_batch, filter_file):
        """Test that saving a filter set that does not exist raises."""
        with pytest.raises(RuntimeError):
            make_batch(2).save_filters(5, filter_file)

    def test_saving_an_unknown_label_raises(self, make_batch, filter_file):
        """Test that saving a label nothing carries raises."""
        with pytest.raises(RuntimeError):
            make_batch(2).save_filters("nope", filter_file)


class TestLoadFilters:
    """Loading filters back into a batch that has already been calculated."""

    def test_loaded_filters_are_applied_on_the_next_calculate(
        self, make_batch, mock, tmp_path
    ):
        """Test that loaded filters are applied by the next calculation."""
        saved = make_batch(1)
        saved.add_time_filter(0, "window", 1.0, 2.0)
        path = str(tmp_path / "filters.json")
        saved.save_filters(0, path)

        batch = make_batch(1)
        batch.calculate()  # the stale result the load has to invalidate
        batch.load_filters(0, path)
        batch.calculate()

        (histogram,) = batch.get_histogram(0)
        np.testing.assert_array_equal(histogram, mock.expected_hist(frames=(1, 2)))

    def test_loading_all_resizes_the_batch(self, make_batch, mock, tmp_path):
        """Test that loading 'all' resizes the batch to fit the file."""
        saved = make_batch(2)
        saved.add_time_filter(1, "window", 1.0, 2.0)
        path = str(tmp_path / "filters.json")
        saved.save_filters("all", path)

        batch = make_batch(1)
        batch.load_filters("all", path)
        batch.calculate()
        histograms = batch.get_histogram("all")

        assert len(batch) == 2
        np.testing.assert_array_equal(histograms[0], mock.expected_hist())
        np.testing.assert_array_equal(histograms[1], mock.expected_hist(frames=(1, 2)))

    def test_load_restores_the_binning(self, make_batch, mock, filter_file):
        """
        Test that loading restores the saved binning, rather than keeping
        the binning the filter set already had.
        """
        saved = make_batch(1)
        saved.set_histogram_settings(0, mock.hist_min, mock.hist_max, 8)
        saved.save_filters(0, filter_file)

        batch = make_batch(2)
        batch.load_filters(1, filter_file)
        batch.calculate()
        histograms = batch.get_histogram("all")

        assert histograms[1].shape[2] == 8
        # the filter set that wasn't loaded into keeps its own binning
        assert histograms[0].shape[2] == mock.hist_bins

    def test_load_restores_the_label(self, make_batch, filter_file):
        """Test that loading relabels the filter set it loads into."""
        saved = make_batch(1)
        saved.set_label(0, "my_favourite")
        saved.save_filters(0, filter_file)

        batch = make_batch(2)
        batch.load_filters(1, filter_file)

        assert batch.labels == [None, "my_favourite"]

    def test_loading_all_restores_the_labels(self, make_batch, filter_file):
        """Test that loading 'all' restores every saved label."""
        saved = make_batch(3)
        saved.set_label(0, "first")
        saved.set_label(1, "second")
        saved.set_label(2, "third")
        saved.save_filters("all", filter_file)

        batch = make_batch(1)
        batch.load_filters("all", filter_file)

        assert batch.labels == ["first", "second", "third"]

    def test_save_and_load_by_label(self, make_batch, mock, filter_file):
        """Test that saving and loading both take a label in place of an index."""
        saved = make_batch(2)
        saved.set_label(1, "source")
        saved.add_time_filter("source", "window", 1.0, 2.0)
        saved.save_filters("source", filter_file)

        batch = make_batch(2)
        batch.set_label(0, "target")
        batch.load_filters("target", filter_file)
        batch.calculate()
        histograms = batch.get_histogram("all")

        np.testing.assert_array_equal(histograms[0], mock.expected_hist(frames=(1, 2)))
        np.testing.assert_array_equal(histograms[1], mock.expected_hist())

    def test_extras_in_the_file_are_ignored(self, make_batch, mock, filter_file):
        """Test that extras in the file are ignored, not read back or rejected."""
        saved = make_batch(1)
        saved.add_time_filter(0, "window", 1.0, 2.0)
        saved.save_filters(0, filter_file, extras={"colour": "red"})

        batch = make_batch(1)
        batch.load_filters(0, filter_file)
        batch.calculate()

        (histogram,) = batch.get_histogram(0)
        np.testing.assert_array_equal(histogram, mock.expected_hist(frames=(1, 2)))

    def test_loading_an_all_file_into_one_filter_set_raises(
        self, make_batch, filter_file
    ):
        """Test that loading an 'all' file into one filter set raises."""
        make_batch(2).save_filters("all", filter_file)

        with pytest.raises(RuntimeError):
            make_batch(2).load_filters(0, filter_file)

    def test_loading_a_single_file_into_all_raises(self, make_batch, filter_file):
        """Test that loading a single-set file as 'all' raises."""
        make_batch(2).save_filters(0, filter_file)

        with pytest.raises(RuntimeError):
            make_batch(2).load_filters("all", filter_file)

    def test_loading_a_missing_file_raises(self, make_batch, tmp_path):
        """Test that loading a file that does not exist raises."""
        with pytest.raises(RuntimeError):
            make_batch(1).load_filters(0, str(tmp_path / "nope.json"))

    def test_loading_an_out_of_range_index_raises(self, make_batch, filter_file):
        """Test that loading into a filter set that does not exist raises."""
        make_batch(1).save_filters(0, filter_file)

        with pytest.raises(RuntimeError):
            make_batch(2).load_filters(5, filter_file)

