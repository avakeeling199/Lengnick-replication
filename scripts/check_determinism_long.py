import sys
from tests.test_determinism import run

seed, months, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
macro, snaps, rng_end, _ = run(seed, months=months)   # add a months= param to run()
macro.to_csv(f"{out}_macro.csv"); snaps.to_csv(f"{out}_snaps.csv", index=False)
print("rng_end", repr(rng_end))