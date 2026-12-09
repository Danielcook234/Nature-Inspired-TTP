Please run using python _ _ init _ _.py instance.ttp --time 600


Can change the time if you want just had it in for the competition requirements
Some instances do not work for some reason because of the file reading:
Traceback (most recent call last):
  File "C:\...\pt2\src\pt2\__init__.py", line 243, in <module>
    solve(args.instance, args.time, args.seed)
    ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\...\pt2\src\pt2\__init__.py", line 209, in solve
    inst = Instance(path)
  File "C:\...\pt2\src\pt2\__init__.py", line 33, in __init__
    _, p, w, c = line.split()
    ^^^^^^^^^^
ValueError: not enough values to unpack (expected 4, got 2)

or the list indexing for some reason:
Traceback (most recent call last):
  File "C:\...\pt2\src\pt2\__init__.py", line 244, in <module>
    solve(args.instance, args.time, args.seed)
    ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\...\pt2\src\pt2\__init__.py", line 210, in solve
    inst = Instance(path)
  File "C:\...\pt2\src\pt2\__init__.py", line 50, in __init__
    self.profit = items[:, 0]
                  ~~~~~^^^^^^
IndexError: too many indices for array: array is 1-dimensional, but 2 were indexed

## Improved ACO runner

Run the optional variant from the repository root in an environment with NumPy and SciPy.

```sh
python -m src.pt2.improved_aco --instance src/pt2/a280_n279_bounded-strongly-corr_02.ttp --out runs/small
python -m src.pt2.improved_aco --all --data-dir /path/to/official/resources --out runs/all-nine
```

For the second command, use the nine `.txt` inputs from the [official GECCO 2019 resources](https://github.com/blankjul/gecco19-thief/tree/31ef12f098226d6d339b9d820943e3e242b8e8b3/src/main/resources). Some bundled `.ttp` inputs are truncated. The new loader reports malformed records and mismatches between the header and the data.

The variant keeps pheromone on up to 15 candidate edges per city. It also tries 2-opt reversals and checks their actual loaded travel cost. It retains the higher net-score solution when a trial is worse. Use `--two-opt 0` for the control, or `--start-from PATH` with one explicit `--instance` to start from a route and packing file produced by Daniel's original runner.

Outputs include paired `.x` and `.f` files, per-solution net scores and a run summary. The final time–profit front samples different packings on the retained route. The defaults are a smoke-test budget of four ants, two rounds, 128 item flip trials and four 2-opt trials, with seed 1.
