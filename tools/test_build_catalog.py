import build_catalog as bc
from evaluate import BETTER


def test_every_score_has_its_explanation():
    texts = bc.score_texts()
    assert set(texts) == set(BETTER) and all(texts.values())
    assert texts['shadow.video_darkness'].startswith('the same three')  # a pattern cell (shadow.video_*)


def test_resolve_keeps_the_base_where_the_method_is_the_same():
    base = {'camera': {'method': 'sky_and_depth', 'params': {'a': 1}, 'runtime': 'local'},
            'matte': {'method': 'birefnet', 'params': {}, 'runtime': 'local'}}
    out = bc.resolve({'stages': {'camera': {'method': 'moge2', 'runtime': 'cluster'}}}, base)
    assert out['camera'] == {'method': 'moge2', 'params': {}, 'runtime': 'cluster'}
    assert out['matte'] == base['matte']
    assert bc.resolve({'stages': {'camera': {'method': 'moge2'}}}, {**base, 'camera': {**base['camera'], 'runtime': 'cluster'}}
                      )['camera']['runtime'] == 'cluster'  # the base config's runtime, also for another method
