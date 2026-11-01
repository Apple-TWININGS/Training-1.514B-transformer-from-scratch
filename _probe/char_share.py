rows = {"IndustryCorpus2": 47703079, "CCI3": 34993984, "TeleChat": 28390543,
        "ChineseWebText": 22845052, "wanjuan": 21607483, "SkyPile": 19390950,
        "WuDao": 8747754, "MiChao": 3989999}
mean = {"CCI3": 2126.7, "IndustryCorpus2": 2483.1, "TeleChat": 1727.5,
        "ChineseWebText": 1202.2, "wanjuan": 397.8, "SkyPile": 1505.8,
        "WuDao": 1703.4, "MiChao": 1847.2}
G = 187668844
tot = sum(rows[k] * mean[k] for k in rows)
print(f"{'source':<18}{'rows':>13}{'row_share':>11}{'mean_chars':>12}{'char_share':>12}")
for k in sorted(rows, key=lambda x: -rows[x] * mean[x]):
    print(f"{k:<18}{rows[k]:>13,}{rows[k]/G*100:>10.3f}%{mean[k]:>12.1f}{rows[k]*mean[k]/tot*100:>11.3f}%")
print(f"\ntotal chars (est) = {tot:,}  => ~{tot/1e9:.1f}B chars")
