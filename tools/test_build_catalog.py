import build_catalog as bc
from evaluate import BETTER


def test_every_score_has_its_explanation():
    texts = bc.score_texts()
    assert set(texts) == set(BETTER) and all(texts.values())
    assert texts['shadow.video_darkness'].startswith('the same three')  # a pattern cell (shadow.video_*)


def test_resolve_keeps_the_default_where_the_method_is_the_same():
    default = {'camera': {'method': 'sky_and_depth', 'params': {'a': 1}, 'runtime': 'local'},
               'matte': {'method': 'birefnet', 'params': {}, 'runtime': 'local'}}
    out = bc.resolve({'stages': {'camera': {'method': 'moge2', 'runtime': 'cluster'}}}, default)
    assert out['camera'] == {'method': 'moge2', 'params': {}, 'runtime': 'cluster'}
    assert out['matte'] == default['matte']
    assert 'matte' not in bc.resolve({'kind': 'live'}, default)  # a live object is cut out by the page
