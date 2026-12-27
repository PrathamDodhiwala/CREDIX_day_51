# Assumptions
- Snapshot valuation 21 December 2026, INR millions, synthetic throughout; annual rates decimal, bps = rate × 10,000.
- No live data, rating agency grades, actual CDS quotes or actual IFRS provision. Prior TENOR curve preserved; other loan, equity, derivative inputs generated for this exercise.
- Seed 51021 for data and exposure profiles; 51022 for correlated losses. NumPy, SciPy, pandas, scikit-learn. One-year labelled fixed observation cohort, not current borrower credit records.
- Base collateral haircut 35%; unsecured recovery 15%; two facilities per borrower; no collateral reused; 50% CCF revolving, 0 otherwise; annual EIR effective; contractual year buckets 1–5.
- Model PD physical; pricing hazard risk neutral; TTC shrinkage is illustrative. No model regulatory approval.
- Fixed stage during stress; EDF, ML alternatives, legal collateral/netting, exact standard CDS and full derivative exposure models pending.
- WOE open edges represented by +/-inf; blank collateral ID means unsecured; blank stress target means all; blank application outcome means not run.
- Excel formula sheets are local demonstrations; changing EAD or haircut updates linked EAD, LGD and EL. Other Python reference snapshots do not refresh automatically.
