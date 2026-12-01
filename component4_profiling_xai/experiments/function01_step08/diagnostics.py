"""Finish the timing protocol after a failed equivalence gate, for diagnosis only."""
from unittest.mock import patch

from threadpoolctl import threadpool_limits

from . import benchmark as b, evaluate as e


def main():
    mismatches = {}
    verify = e.verify_pair
    save = b.save

    def audit(arm, frame, name):
        try:
            return verify(arm, frame, name)
        except AssertionError as error:
            mismatches[name] = str(error)
            return {"equivalence_failure": str(error)}

    def publish(name, value):
        if name == "results":
            value["gates"]["equivalence"] = not mismatches
            value["diagnostic_only"] = True
            value["equivalence_failures"] = mismatches
        save(name, value)

    with threadpool_limits(limits=1), patch.object(e, "verify_pair", audit), patch.object(b, "save", publish):
        e.confirm()


if __name__ == "__main__":
    main()
