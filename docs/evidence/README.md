# Evidence checklist (screenshots for the thesis appendix)

Take these on your own machine after `python run_all.py --init`, and save the images in this folder.

1. pgAdmin: schema tree showing raw, staging, clean, quarantine, analytics and audit.
2. pgAdmin query result: `SELECT * FROM audit.cleaning_log ORDER BY step_no;`
3. pgAdmin query result: `SELECT * FROM audit.disposition_summary;`
4. pgAdmin query result: `SELECT * FROM audit.validation_results;` (all checks passed)
5. pgAdmin query result: `SELECT * FROM audit.pipeline_runs;` (status SUCCESS)
6. pgAdmin query result: `SELECT * FROM analytics.v_weekly_revenue LIMIT 20;`
7. Terminal: the end of `python run_all.py --init` showing the hypothesis summary.
8. Terminal: `pytest` with all tests passing.
9. GitHub: the repository page with the folder layout.
