"""Demonstrate five TraCI operations using the balanced traffic scenario."""

import sumolib
import traci

from config import EPISODE_SECONDS, PROJECT_DIR, TRAFFIC_LIGHT_ID

APPROACH_LANES = {
    "north": ("E2_0", "E2_1", "E2_2", "E2_3"),
    "south": ("-E3_0", "-E3_1", "-E3_2", "-E3_3"),
    "east": ("-E1_0", "-E1_1", "-E1_2"),
    "west": ("E0_0", "E0_1", "E0_2"),
}


def start(gui=True):
    """Launch balanced.sumocfg and connect Python to SUMO."""
    traci.start(
        [
            sumolib.checkBinary("sumo-gui" if gui else "sumo"),
            "-c",
            str(PROJECT_DIR / "simulations" / "balanced.sumocfg"),
            "--start",
            "--no-step-log",
            "true",
            *(["--delay", "100", "--quit-on-end", "true"] if gui else []),
        ]
    )


def control(signal_state):
    """Apply a signal state; Python controls when the next phase begins."""
    traci.trafficlight.setRedYellowGreenState(TRAFFIC_LIGHT_ID, signal_state)


def advance():
    """Advance one simulated second, as configured in balanced.sumocfg."""
    traci.simulationStep()


def observe():
    """Read stopped-vehicle counts for the four incoming approaches."""
    return {
        direction: sum(traci.lane.getLastStepHaltingNumber(lane) for lane in lanes)
        for direction, lanes in APPROACH_LANES.items()
    }


def evaluate():
    """Count trips completed during the latest simulation step."""
    return traci.simulation.getArrivedNumber()


def main(gui=True):
    start(gui=gui)
    try:
        # Replay the balanced program, including every yellow and all-red phase.
        phases = traci.trafficlight.getAllProgramLogics(TRAFFIC_LIGHT_ID)[0].phases
        completed_trips = 0
        total_queue = 0
        elapsed = 0

        while elapsed < EPISODE_SECONDS:
            for phase in phases:
                control(phase.state)
                for _ in range(int(phase.duration)):
                    if elapsed >= EPISODE_SECONDS:
                        break
                    advance()
                    queues = observe()
                    completed_trips += evaluate()
                    total_queue += sum(queues.values())
                    elapsed += 1
                if elapsed >= EPISODE_SECONDS:
                    break

            print(
                f"Time: {elapsed}s | Queues: {queues} | "
                f"Vehicles: {traci.vehicle.getIDCount()} | "
                f"Completed trips: {completed_trips}"
            )

        print(f"Average total incoming queue: {total_queue / elapsed:.2f} vehicles")
        print(f"Completed trips in {elapsed}s: {completed_trips}")
    finally:
        traci.close()


if __name__ == "__main__":
    main()
