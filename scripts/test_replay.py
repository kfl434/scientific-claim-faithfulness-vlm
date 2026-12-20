"""Regression tests for a completed offline replay. No model dependencies."""
import csv
import json
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(sys.argv.pop(1)) if len(sys.argv) > 1 else Path('build')


def read(name):
    with (OUT/name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


class Replay(unittest.TestCase):
    def test_means(self):
        rows = read('prompt_means.csv')
        self.assertEqual([round(float(x['macro_f1']), 3) for x in rows],
                         [.256,.286,.304,.197,.335,.377,.401,.329])

    def test_intervals(self):
        rows = read('bootstrap.csv')
        self.assertEqual(len(rows), 24)
        q = [[round(float(x[k]),3) for k in ['delta_vs_A','low','high']]
             for x in rows if 'Qwen3.6' in x['model'] and x['prompt']=='C']
        self.assertEqual(q, [[.126,.043,.194],[.131,.067,.192]])

    def test_traces(self):
        rows = read('operations.csv')
        self.assertEqual([int(x['cells']) for x in rows], [1200]*4)
        self.assertEqual([round(float(x['output_tokens'])) for x in rows], [130,132,24,407])
        self.assertEqual([int(x['truncated_attempts']) for x in rows], [4,5,0,11])
        cost = json.loads((OUT/'cost.json').read_text('utf8'))
        self.assertAlmostEqual(cost['total'],42.7477112)
        self.assertEqual(cost['cell_caps'], {'2048':106,'8192':4678,'16384':16})

    def test_figures(self):
        for name in ['heatmap','classes','audit']:
            chart = ET.parse(OUT/(name+'.svg')).getroot()
            self.assertTrue(chart.tag.endswith('}svg'))
            self.assertGreater(len(chart), 20)

    def test_cells(self):
        self.assertEqual(len(read('main_table.csv')),36)
        self.assertEqual(len(read('human_audit_summary.csv')),16)
        self.assertEqual(len(read('binary_error_summary.csv')),36)
        self.assertEqual(len(read('per_class_official_metrics.csv')),180)


if __name__ == '__main__':
    unittest.main()
