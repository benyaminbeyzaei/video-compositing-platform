# tools/make_starter.py without data: where an item's input video is found and where it goes in the zip.
import pytest

from make_starter import input_files


def test_an_input_is_found_in_either_folder_and_packed_under_data_inputs(tmp_path):
    for f in ('data/inputs/new.mp4', 'data/inputs/new.json', 'data/prepared/inputs/old.mp4', 'data/inputs/old.json',
              'data/inputs/both.mp4', 'data/prepared/inputs/both.mp4'):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text(f)
    assert input_files('new', tmp_path) == {'data/inputs/new.mp4': tmp_path / 'data/inputs/new.mp4',
                                            'data/inputs/new.json': tmp_path / 'data/inputs/new.json'}
    assert input_files('old', tmp_path) == {'data/inputs/old.mp4': tmp_path / 'data/prepared/inputs/old.mp4',
                                            'data/inputs/old.json': tmp_path / 'data/inputs/old.json'}
    assert input_files('both', tmp_path) == {'data/inputs/both.mp4': tmp_path / 'data/inputs/both.mp4'}


def test_a_missing_source_video_stops_the_build(tmp_path):
    (tmp_path / 'data/inputs').mkdir(parents=True)
    (tmp_path / 'data/inputs/gone.json').write_text('{}')
    with pytest.raises(SystemExit, match='no source video gone'):
        input_files('gone', tmp_path)
