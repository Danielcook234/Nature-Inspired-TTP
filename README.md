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
