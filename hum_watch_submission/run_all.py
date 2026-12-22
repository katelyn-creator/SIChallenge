"""Single CLI entry point for the Hum Watch end-to-end simulation & verification suite.

Usage:
    python run_all.py
    python run_all.py --fleets 40 --rl-episodes 10 --offline-council
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hum_watch.agency import AutonomousHumWatchAgent
from hum_watch.config import SimulationConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Hum Watch Autonomous End-to-End Simulation Suite")
    parser.add_argument("--fleets", type=int, default=40, help="Number of randomized synthetic fleets (default: 40)")
    parser.add_argument("--units-per-fleet", type=int, default=5, help="Transformers per fleet (default: 5)")
    parser.add_argument("--rl-episodes", type=int, default=10, help="Offline Primal-Dual RL episodes (default: 10)")
    parser.add_argument("--rl-pop", type=int, default=6, help="RL population size per episode (default: 6)")
    parser.add_argument("--seed", type=int, default=20261221, help="Fixed deterministic master seed")
    parser.add_argument("--offline-council", action="store_true", help="Force offline deterministic LLM council even if API keys exist")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    sim_cfg = SimulationConfig(
        master_seed=args.seed,
        num_fleets=args.fleets,
        units_per_fleet=args.units_per_fleet,
    )
    agent = AutonomousHumWatchAgent(project_root=project_root, sim_cfg=sim_cfg)
    agent.run(
        rl_episodes=args.rl_episodes,
        rl_pop_size=args.rl_pop,
        allow_live_llms=not args.offline_council,
    )


if __name__ == "__main__":
    main()
