# Shared cycle-based SUMO environment for fixed-time and Q-learning control.

import sumolib
import traci

from config import (
    CYCLE_SECONDS,  # 100
    EPISODE_SECONDS,    # 3600
    NET_FILE,
    QUEUE_THRESHOLDS,
    SIMULATION_STEP_SECONDS, # 1
    TIMING_PLANS,
    TRAFFIC_LIGHT_ID,
)


class SUMOEnvironment:
    APPROACHES = ("north", "south", "east", "west")

    def __init__(self):
        """Create an environment without starting SUMO."""
        self._connection = None
        if SIMULATION_STEP_SECONDS != 1:
            raise ValueError("Cycle rewards require one-second simulation steps.")
        # Verified against the fixed network geometry: traffic arriving FROM
        # each direction. Update this mapping if the network lanes change.
        self.approach_lanes = {
            "north": ("E2_0", "E2_1", "E2_2", "E2_3"),  # E2_0: lane 0 on edge 2
            "south": ("-E3_0", "-E3_1", "-E3_2", "-E3_3"),
            "east": ("-E1_0", "-E1_1", "-E1_2"),
            "west": ("E0_0", "E0_1", "E0_2"),
        }

    def reset(self, route_file, seed, gui=False, tripinfo_output=None):
        """Start an episode with the chosen demand and seed; return the initial state.

        Set gui=True to display SUMO's graphical interface.
        """
        # Start a fresh episode; use the same demand and seed for both controllers.
        self.close()
        traci.start([
            sumolib.checkBinary("sumo-gui" if gui else "sumo"),
            "--net-file", str(NET_FILE),
            "--route-files", str(route_file),
            "--seed", str(seed),
            "--begin", "0",
            "--step-length", str(SIMULATION_STEP_SECONDS),
            "--start",
            "--no-step-log", "true",
            *(["--tripinfo-output", str(tripinfo_output),
               "--tripinfo-output.write-unfinished", "true"] if tripinfo_output else []),
            # Let close/reset finish without SUMO-GUI's termination dialog.
            *(["--quit-on-end", "true"] if gui else []),
        ])
        self._connection = traci.getConnection()
        lights = self._connection.trafficlight
        self._phases = lights.getAllProgramLogics(TRAFFIC_LIGHT_ID)[0].phases
        # Clear measurements so each episode is evaluated independently.
        self.elapsed_seconds = 0
        self.decisions = 0
        self.departed = 0
        self.arrived = 0
        self.queue_vehicle_seconds = 0
        # Direct state control disables SUMO's automatic phase switching.
        lights.setRedYellowGreenState(TRAFFIC_LIGHT_ID, self._phases[0].state)
        # No preceding cycle exists at reset; the network starts empty.
        self.state = (0, 0, 0, 0)
        return self.state

    def step(self, action):
        """Run one 100-second cycle using a timing-plan action (0, 1, or 2).

        Return (next_state, reward, done, info). Stop stepping when done is True.
        info['state'] is the observation BEFORE this action, for the learning
        transition (state, action, reward, next_state, done).
        """
        if self._connection is None:
            raise RuntimeError("Call reset() before step().")
        if self.elapsed_seconds >= EPISODE_SECONDS:
            raise RuntimeError("Episode complete; call reset() before another step().")
        state = self.state
        # One action selects the green timings for one complete 100-second cycle.
        durations = [int(phase.duration) for phase in self._phases]
        # Change only phases 0, 3, 6, 9; keep every yellow and all-red duration.
        durations[::3] = TIMING_PLANS[action]
        if any(phase.duration != int(phase.duration) for phase in self._phases):
            raise ValueError("Phase durations must be whole seconds.")
        if sum(durations) != CYCLE_SECONDS:
            raise ValueError("Each timing plan must run one complete 100-second cycle.")
        cycle_queue = 0
        queue_samples = []
        departed = arrived = 0
        for phase, duration in zip(self._phases, durations):
            self._connection.trafficlight.setRedYellowGreenState(
                TRAFFIC_LIGHT_ID, phase.state
            )
            for _ in range(duration):
                # Measure queues every second, including during clearance phases.
                self._connection.simulationStep()
                queues = self._queues()
                queue_samples.append(queues)
                cycle_queue += sum(queues)
                departed += self._connection.simulation.getDepartedNumber()
                arrived += self._connection.simulation.getArrivedNumber()
                self.elapsed_seconds += SIMULATION_STEP_SECONDS

        self.decisions += 1
        self.departed += departed
        self.arrived += arrived
        self.queue_vehicle_seconds += cycle_queue * SIMULATION_STEP_SECONDS
        average_queue = cycle_queue * SIMULATION_STEP_SECONDS / CYCLE_SECONDS
        average_queues = tuple(
            sum(sample[i] for sample in queue_samples) / CYCLE_SECONDS
            for i in range(4)
        )
        # Next decision starts at phase zero, after the final all-red completes.
        self._connection.trafficlight.setRedYellowGreenState(
            TRAFFIC_LIGHT_ID, self._phases[0].state
        )
        # This completed cycle becomes the observation for the NEXT action.
        self.state = self._state(average_queues)
        info = {
            "state": state,
            "action": action,
            "next_state": self.state,
            "elapsed_seconds": self.elapsed_seconds,
            "decisions": self.decisions,
            "queues": queues,
            "average_queues": average_queues,
            "queue_samples": tuple(queue_samples),
            "average_queue": average_queue,
            "episode_average_queue": self.queue_vehicle_seconds / self.elapsed_seconds,
            "departed": departed,
            "arrived": arrived,
            "total_departed": self.departed,
            "total_arrived": self.arrived,
            "vehicles_in_network": self._connection.vehicle.getIDCount(),
            "pending_vehicles": len(self._connection.simulation.getPendingVehicles()),
        }
        return (
            self.state,
            # Smaller queues give a higher reward (closer to zero).
            -average_queue,
            # One episode is 3,600 simulated seconds: 36 complete decisions.
            self.elapsed_seconds >= EPISODE_SECONDS,
            info,
        )

    def _queues(self):
        """Return stopped-vehicle counts in north, south, east, west order."""
        # Count stopped vehicles across all lanes of each incoming approach.
        return tuple(
            sum(self._connection.lane.getLastStepHaltingNumber(lane)
                for lane in self.approach_lanes[direction])
            for direction in self.APPROACHES
        )

    @staticmethod
    def _state(average_queues):
        """Categorize preceding-cycle average queues in N/S/E/W order."""
        return tuple(
            sum(queue >= threshold for threshold in QUEUE_THRESHOLDS)
            for queue in average_queues
        )

    def close(self):
        """Close the SUMO connection and release the running simulation."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None
