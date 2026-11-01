exact = {'IndustryCorpus2': 47703079, 'CCI3': 34993984, 'TeleChat': 28390543,
         'ChineseWebText': 22845052, 'wanjuan': 21607483, 'SkyPile': 19390950,
         'WuDao': 8747754, 'MiChao': 3989999}
samp = {'IndustryCorpus2': 305300, 'CCI3': 223964, 'TeleChat': 181700,
        'ChineseWebText': 146208, 'wanjuan': 138288, 'SkyPile': 124104,
        'WuDao': 55984, 'MiChao': 25536}
G = 187668844
N = 1201084
k = G / N
print("scale k =", k, "sample rows =", N, "sum(sample) =", sum(samp.values()))
hdr = f"{'source':<18}{'exact_rows':>13}{'exact_pct':>11}{'sample_rows':>12}{'sample*k':>13}{'rel_ppm':>10}"
print(hdr)
for s in sorted(exact, key=lambda x: -exact[x]):
    e = exact[s]; sc = samp[s]; est = sc * k
    print(f"{s:<18}{e:>13,}{e/G*100:>10.4f}%{sc:>12,}{est:>13,.0f}{abs(e-est)/e*1e6:>10.1f}")
print(f"{'TOTAL':<18}{sum(exact.values()):>13,}{100.0:>10.4f}%{sum(samp.values()):>12,}")
