# -*- coding: utf-8 -*-
"""Tests unitaires du bonus, sur des données synthétiques.
Exécution : python test_learning_to_rank.py
Ne modifie ni les données MEDLINE ni les fichiers du groupe.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from learning_to_rank import (FEATURE_MODELS, ORACLE_MODELS, build_dataset,
                              cross_validate_ltr, make_ranking)


class TestLearningToRank(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.names = FEATURE_MODELS + sorted(ORACLE_MODELS)
        self.qrels = {q: {q, q + 5} for q in range(1, 11)}
        self.n_docs = 20
        self.rng = np.random.default_rng(42)
        for m in self.names:
            rows = []
            for q, relevant in self.qrels.items():
                scores = self.rng.uniform(0, .2, self.n_docs)
                for d in relevant:
                    scores[d - 1] += .8
                if m == 'LM_MLE':
                    scores[:] = -1000  # scores constants : normalisation à 0
                if m in ORACLE_MODELS:
                    scores = np.array([float(d in relevant) for d in range(1, self.n_docs + 1)])
                for r, i in enumerate(np.argsort(-scores, kind='stable'), 1):
                    rows.append((q, r, int(i + 1), scores[i]))
            pd.DataFrame(rows, columns=['qid', 'rank', 'doc_id', 'score']).to_csv(
                self.folder / f'{m}.csv', index=False)

    def dataset(self):
        return build_dataset(self.folder, self.qrels, self.names,
                             n_docs=self.n_docs, n_queries=10)

    def test_dataset_and_no_label_features(self):
        data, runs = self.dataset()
        self.assertEqual(len(data), 200)
        self.assertEqual(data.label.sum(), 20)
        self.assertTrue((data.LM_MLE == 0).all())
        self.assertTrue(((data[FEATURE_MODELS] >= 0) & (data[FEATURE_MODELS] <= 1)).all().all())
        self.assertTrue(ORACLE_MODELS.isdisjoint(data.columns))
        self.assertEqual(set(runs), set(self.names))

    def test_cross_validation_and_ranking(self):
        data, _ = self.dataset()
        pred, folds, weights = cross_validate_ltr(data, 5)
        self.assertEqual(len(weights), 5)
        self.assertTrue(pred.score.between(0, 1).all())
        for _, row in folds.iterrows():
            tr = set(row.train_queries.split())
            te = set(row.test_queries.split())
            self.assertFalse(tr & te)
            self.assertEqual(len(te), 2)
        ranking = make_ranking(pred)
        self.assertEqual(list(ranking.columns), ['qid', 'rank', 'doc_id', 'score'])
        self.assertEqual(len(ranking), 200)
        for q, g in ranking.groupby('qid'):
            self.assertEqual(g['rank'].tolist(), list(range(1, 21)))
            self.assertTrue(g.score.is_monotonic_decreasing)
            self.assertEqual(set(g.doc_id.iloc[:2]), self.qrels[q])

    def test_ties_are_deterministic(self):
        data = pd.DataFrame({'qid': [1, 1, 1], 'doc_id': [3, 1, 2],
                             'score': [.5, .5, .8]})
        self.assertEqual(make_ranking(data).doc_id.tolist(), [2, 1, 3])

    def test_missing_pair_rejected(self):
        path = self.folder / 'BM25.csv'
        df = pd.read_csv(path).iloc[:-1]
        df.to_csv(path, index=False)
        with self.assertRaises(ValueError):
            self.dataset()

    def test_duplicate_rejected(self):
        path = self.folder / 'VSM.csv'
        df = pd.read_csv(path)
        pd.concat([df, df.iloc[:1]]).to_csv(path, index=False)
        with self.assertRaises(ValueError):
            self.dataset()


if __name__ == '__main__':
    unittest.main(verbosity=2)
