"""Keep failed pages and distinguish scoring rules from model identity."""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from score_pilot_eval import prediction_population, ruler_identity  # noqa: E402


def test_scoring_population_keeps_empty_and_truncated_pages_with_dotted_names():
    rows = [{'record_id':'paper.v1.jpg','status':'empty','response':''},
            {'record_id':'paper.v2.png','status':'truncated','response':'partial'}]
    assert set(prediction_population(rows, {'paper.v1','paper.v2'})) == {'paper.v1','paper.v2'}


@pytest.mark.parametrize('rows', [[],
    [{'record_id':'a.jpg','status':'ok'},{'record_id':'a.png','status':'ok'}],
    [{'record_id':'unexpected.jpg','status':'ok'}],
    [{'record_id':'a.jpg','status':'missing'}]])
def test_scoring_refuses_incomplete_colliding_and_unknown_outcomes(rows):
    with pytest.raises(ValueError):
        prediction_population(rows, {'a'})


def test_ruler_identity_ignores_run_path_but_tracks_scoring_code_and_timeout():
    ruler = {'schema':'odb-ruler-v1','image_digest':'image','harness_sha256':'harness',
             'dataset_sha256':'gt','scoring_config':{'match_timeout':3600},
             'dataset_manifest':{'n_pages':1651},
             'evidence':{'scorer_tree':{'sha256':'scorer'},
                         'dataset_sha256':{'path':'/run/a','derived_from':{'serializer_sha256':'serializer'}}}}
    same = copy.deepcopy(ruler)
    same['evidence']['dataset_sha256']['path'] = '/run/b'
    assert ruler_identity(same,'cleaner') == ruler_identity(ruler,'cleaner')
    different = copy.deepcopy(ruler)
    different['scoring_config']['match_timeout'] = 420
    assert ruler_identity(different,'cleaner') != ruler_identity(ruler,'cleaner')
    assert ruler_identity(ruler,'other-cleaner') != ruler_identity(ruler,'cleaner')
