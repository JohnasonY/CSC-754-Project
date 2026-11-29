"""Check the fixed-time schedule, lane queues, and clean episode resets.

Run with --gui --scenarios balanced for a paused visual queue inspection.
Stopped vehicles are red and moving vehicles cyan during the inspection.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from unittest.mock import patch

from config import CYCLE_SECONDS, PROJECT_DIR, RESULTS_DIR, SCENARIOS, TIMING_PLANS, TRAFFIC_LIGHT_ID
from environment.environment import SUMOEnvironment


def check_scenario(scenario, gui):
    env = SUMOEnvironment()
    try:
        initial_state = env.reset(SCENARIOS[scenario], seed=42, gui=gui)
        original_file = PROJECT_DIR / 'backups' / 'intersection_fixed_trafficLigh.net.xml'
        logic = ET.parse(original_file).find(f".//tlLogic[@id='{TRAFFIC_LIGHT_ID}']")
        original = [(float(p.attrib['duration']), p.attrib['state']) for p in logic]
        actual = [(p.duration, p.state) for p in env._phases]
        assert actual == original, 'Loaded schedule differs from the preserved original'
        durations = [int(duration) for duration, _ in original]
        assert durations[::3] == list(TIMING_PLANS[0]) == [10, 30, 10, 30]
        assert durations[1::3] == [3] * 4
        assert durations[2::3] == [2] * 4
        assert sum(durations) == CYCLE_SECONDS == 100
        expected = [state for duration, state in original for _ in range(int(duration))]
        observed_states, independent_queues = [], []
        real_step = env._connection.simulationStep

        def checked_step():
            index = len(observed_states)
            before = env._connection.simulation.getTime()
            signal = env._connection.trafficlight.getRedYellowGreenState(TRAFFIC_LIGHT_ID)
            assert signal == expected[index], f'Wrong signal during second {index}'
            observed_states.append(signal)
            real_step()
            assert env._connection.simulation.getTime() == before + 1
            # Independently count vehicle speeds instead of lane halting totals.
            counts = tuple(
                sum(env._connection.vehicle.getSpeed(vehicle) < 0.1
                    for lane in env.approach_lanes[direction]
                    for vehicle in env._connection.lane.getLastStepVehicleIDs(lane))
                for direction in env.APPROACHES
            )
            independent_queues.append(counts)

        with patch.object(env._connection, 'simulationStep', side_effect=checked_step):
            first_state, first_reward, _, first_info = env.step(0)
        assert observed_states == expected
        assert tuple(independent_queues) == first_info['queue_samples']
        assert first_info['elapsed_seconds'] == 100
        assert env._connection.simulation.getTime() == 100
        assert first_reward == -sum(map(sum, independent_queues)) / 100
        assert env._connection.trafficlight.getRedYellowGreenState(TRAFFIC_LIGHT_ID) == original[0][1]
        print(f'{scenario}: schedule and 100 independent queue samples passed.', flush=True)
        print(f"At 100 seconds, N/S/E/W stopped counts: {first_info['queues']}", flush=True)
        if gui:
            # Diagnostic colors do not change vehicle behavior or queues.
            for vehicle in env._connection.vehicle.getIDList():
                stopped = env._connection.vehicle.getSpeed(vehicle) < 0.1
                env._connection.vehicle.setColor(vehicle, (255, 0, 0, 255) if stopped else (0, 200, 255, 255))
            print('GUI is held at 100 seconds: stopped=red, moving=cyan.', flush=True)
            input('Inspect the incoming approaches, then press Enter to continue: ')
        env.step(0)
        assert env.elapsed_seconds == 200
        # Reuse this object to ensure reset clears an existing episode.
        reset_state = env.reset(SCENARIOS[scenario], seed=42, gui=False)
        assert reset_state == initial_state == (0, 0, 0, 0)
        assert env.elapsed_seconds == env.decisions == 0
        assert env.departed == env.arrived == env.queue_vehicle_seconds == 0
        assert env._connection.simulation.getTime() == 0
        assert env._connection.vehicle.getIDCount() == 0
        assert env._queues() == (0, 0, 0, 0)
        state, reward, _, info = env.step(0)
        assert state == first_state and reward == first_reward
        assert info['queue_samples'] == first_info['queue_samples']
        assert info['total_departed'] == first_info['total_departed']
        assert info['total_arrived'] == first_info['total_arrived']
        print(f'{scenario}: clean reset and first-cycle repeatability passed.', flush=True)
        return {
            'seed': 42,
            'original_schedule_file': str(original_file),
            'phases': [{'duration': duration, 'state': signal} for duration, signal in original],
            'cycle_seconds': 100,
            'signal_seconds_checked': len(observed_states),
            'independent_queue_samples_checked': len(independent_queues),
            'queues_at_100_seconds': first_info['queues'],
            'first_cycle_reward': first_reward,
            'same_object_reset_passed': True,
            'first_cycle_repeatability_passed': True,
            'gui_opened_for_manual_inspection': gui,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--scenarios', nargs='+', choices=tuple(SCENARIOS), default=list(SCENARIOS))
    args = parser.parse_args()
    results = {scenario: check_scenario(scenario, args.gui) for scenario in args.scenarios}
    output = RESULTS_DIR / 'fixed_time_baseline'
    output.mkdir(parents=True, exist_ok=True)
    path = output / ('gui_checks.json' if args.gui else 'checks.json')
    path.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(f'Saved checks: {path}', flush=True)


if __name__ == '__main__':
    main()
