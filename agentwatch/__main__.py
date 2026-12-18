"""Command line: serve, ask, eval, drift-report.

python -m agentwatch serve
python -m agentwatch ask "Why can't I average p95 latency?"
python -m agentwatch eval
python -m agentwatch drift-report requests.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import threading
from dataclasses import asdict
from pathlib import Path

from .config import Settings
from .drift import load_baseline, read_log, weekly_report
from .evals import print_faithfulness_eval, run_eval, run_faithfulness_eval
from .server import build_agent, make_server, schedule_eval
from .telemetry import setup_tracing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentwatch")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("serve", help="run the HTTP service")
    ask = sub.add_parser("ask", help="ask one question and print the result")
    ask.add_argument("question")
    ask.add_argument("--user", default="cli")
    sub.add_parser("eval", help="run the golden eval and print the score")
    sub.add_parser("eval-faithfulness", help="compare lexical and labeled reference scores offline")
    report = sub.add_parser("drift-report", help="weekly drift summary from a request log")
    report.add_argument("log", type=Path)
    args = parser.parse_args(argv)

    if args.command == "eval-faithfulness":
        print_faithfulness_eval(run_faithfulness_eval())
        return 0

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings.from_env()
    provider = setup_tracing()
    try:
        if args.command == "serve":
            server = make_server(settings)
            agent = server.RequestHandlerClass.agent  # type: ignore[attr-defined]
            schedule_eval(agent, settings.eval_interval_s, threading.Event())
            logging.info("serving on %s:%d (backend=%s)", settings.host, settings.port, settings.backend)
            with contextlib.suppress(KeyboardInterrupt):
                server.serve_forever()
        elif args.command == "ask":
            result = build_agent(settings).run(args.question, args.user)
            print(json.dumps(asdict(result), indent=2))
        elif args.command == "eval":
            score, cases = run_eval(build_agent(settings))
            for c in cases:
                print(f"{c.score:.2f}  cited={'yes' if c.cited_right_note else 'no ':3}  {c.question}")
            print(f"\nscore {score:.3f} over {len(cases)} questions")
        elif args.command == "drift-report":
            rows = weekly_report(read_log(args.log), load_baseline())
            print(json.dumps([asdict(r) for r in rows], indent=2))
    finally:
        provider.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
