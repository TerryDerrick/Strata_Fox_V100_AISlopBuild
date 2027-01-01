import csv
def load(p):
    enc = 'utf-16' if open(p, 'rb').read(2) == b'\xff\xfe' else 'utf-8-sig'
    return {r[0]: (r[1], r[2]) for r in csv.reader(open(p, encoding=enc)) if r and r[0] != 'metric'}
r = r'C:\Users\Fox\Documents\Strata\Workspace\strata\results'
b, h = load(rf'{r}\base-metrics-pivot.csv'), load(rf'{r}\head-metrics-pivot.csv')
print(f'{"metric":62s} {"base":>15s} {"head":>15s}')
for m in sorted(b):
    print(f'{m:62s} {b[m][1]:>15s} {h.get(m, ("","?"))[1]:>15s}')
