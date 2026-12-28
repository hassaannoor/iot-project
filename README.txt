IoT-Based Smart Sprinkler Irrigation System for Potato and Mustard Crops
Latency-Aware Fog Node Selection (LA-FNS) and Task Migration  -  CS335 Internet of Things, BESE-14 (AB), Fall 2026
Group: Farooq Shafi, Muhammad Hassaan Noor, Moazam Saif, Hassan Abbas

Files
  la_fns.py                      LA-FNS core: delay model, Task/FogNode classes, workload generator, execution engine,
                                 the five baselines, LAFNS selector, simulation driver
  run_experiments.py             LA-FNS evaluation: single-request demo, trace, 30-seed comparison, per-priority, ablation, figures
  migration.py                   Task-migration module: dynamic load, monitoring, overload detection, basic and proposed migration
  run_migration_experiments.py   Migration evaluation: walk-through, 30-seed comparison, state-size sensitivity, ablation, figures
  output_a2.txt                  Console output of run_experiments.py
  output_migration.txt           Console output of run_migration_experiments.py
  results/                       Figures produced by the two experiment scripts

Run (Python 3.8+, needs matplotlib):
  pip install matplotlib
  python run_experiments.py
  python run_migration_experiments.py
Seeds 0-29 are fixed, so the results are reproducible.

Timeline
  Developed 14-28 December 2026 on one shared laptop, mostly in the first week, with the rest finished at the end.
  The commits were split by component afterwards. Author dates before 28 December are approximate, were added
  later from memory, and use a nominal time of 12:00; the commit dates show when the history was actually written.
