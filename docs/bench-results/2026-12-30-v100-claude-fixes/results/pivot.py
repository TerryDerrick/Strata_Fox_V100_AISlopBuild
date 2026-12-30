#!/usr/bin/env python3
"""Pivot the ncu --csv --metrics output for one side into metric,value rows."""
import csv, sys
rows = []
for r in csv.reader(open(sys.argv[1], encoding='utf-16', errors='replace')):
    if len(r) > 14 and r[11] == 'Command line profiler metrics':
        rows.append((r[12], r[13], r[14]))
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["metric", "unit", "value"])
out.writerows(rows)
