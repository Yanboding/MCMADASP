import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from param_generation.steady_state_restart import transform


def record():
    return {
        'experiment_name': 'cs_alp_steady_state', 'uid': 'source', 'warm_up_periods': 2,
        'init_state': [[0, 0], [0, 0], [0]], 'sample_path': [[1], [2], [3], [4]],
        'period_weights': [1.0, 0.99], 'terminal': 'absorbed', 'path_weight': 0.5, 'path_stratum': 0,
        'warm_up_policy_id': 'row_gen_alp',
        'policy_specs': [
            {'policy_id': 'row_gen_alp', 'agent_name': 'row_gen_alp', 'agent_args': {'coefficients': [1.0, 2.0]}},
            {'policy_id': 'myopic', 'agent_name': 'myopic', 'agent_args': {}},
        ],
    }


class SteadyStateRestartTest(unittest.TestCase):
    def test_restarts_at_the_warm_up_state_with_the_same_tail(self):
        updated = transform(record(), [[3, 1], [0, 0], [2]], 'restart', ['alp_greedy', 'row_gen_alp'])
        self.assertEqual(updated['init_state'], [[3, 1], [0, 0], [2]])
        self.assertEqual(updated['sample_path'], [[3], [4]])
        self.assertEqual(updated['warm_up_periods'], 0)
        self.assertIsNone(updated['warm_up_policy_id'])
        self.assertTrue(updated['skip_information_relaxation'])
        for key in ('period_weights', 'terminal', 'path_weight', 'path_stratum'):
            self.assertEqual(updated[key], record()[key])
        self.assertEqual(updated['experiment_name'], 'restart')
        self.assertNotEqual(updated['uid'], 'source')

    def test_every_policy_gets_the_alp_coefficients_of_the_record(self):
        updated = transform(record(), [[3, 1], [0, 0], [2]], 'restart', ['alp_greedy', 'row_gen_alp'])
        self.assertEqual(updated['policy_specs'], [
            {'policy_id': 'alp_greedy', 'agent_name': 'alp_greedy', 'agent_args': {'coefficients': [1.0, 2.0]}},
            {'policy_id': 'row_gen_alp', 'agent_name': 'row_gen_alp', 'agent_args': {'coefficients': [1.0, 2.0]}},
        ])


if __name__ == '__main__':
    unittest.main()
