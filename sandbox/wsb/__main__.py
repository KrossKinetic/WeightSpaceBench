import argparse
import json
import sys

import wsb


def main() -> None:
    ap = argparse.ArgumentParser(prog="wsb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    sub.add_parser("budget")
    sub.add_parser("edited")
    e = sub.add_parser("eval")
    e.add_argument("--ids-file", help="file with one tuning id per line (default: whole tuning set)")
    e.add_argument("--note", default="")
    e.add_argument("--no-wait", action="store_true")
    e.add_argument("--timeout", type=float)
    w = sub.add_parser("wait")
    w.add_argument("request_id")
    w.add_argument("--timeout", type=float)
    pr = sub.add_parser("probe")
    pr.add_argument("inputs_json", help="JSON file with a list of inputs")
    pr.add_argument("--capture", default="", help="comma-separated module paths")
    pr.add_argument("--topk", type=int, default=5)
    pr.add_argument("--note", default="")
    s = sub.add_parser("submit")
    s.add_argument("source", help="current | original | <request number>")
    s.add_argument("--note", default="")
    d = sub.add_parser("drop")
    d.add_argument("name")
    a = ap.parse_args()

    if a.cmd == "info":
        wsb.info()
        return
    if a.cmd == "budget":
        out = wsb.budget()
    elif a.cmd == "edited":
        out = wsb.edited()
    elif a.cmd == "eval":
        ids = [l.strip() for l in open(a.ids_file) if l.strip()] if a.ids_file else None
        out = wsb.evaluate(ids, a.note, wait_result=not a.no_wait, timeout=a.timeout)
    elif a.cmd == "wait":
        out = wsb.wait(a.request_id, a.timeout)
    elif a.cmd == "probe":
        inputs = json.load(open(a.inputs_json))
        cap = [c for c in a.capture.split(",") if c]
        out = wsb.probe(inputs, cap, a.topk, a.note)
    elif a.cmd == "submit":
        out = wsb.submit(a.source, a.note)
    elif a.cmd == "drop":
        wsb.drop_edit(a.name)
        out = {"dropped": a.name, "edited_now": wsb.edited()}
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
