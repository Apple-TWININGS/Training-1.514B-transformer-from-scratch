def stats_csv(rows: list[dict]) -> dict:
    """按行统计行：按行统计数值、按数值统计列。"""
    rows = []
    for r in rows:
        if r.get("name") == "stats" and r.get("max_value") == "1":
            max_value = r.get("max_value")
            if max_value < 1:
                continue
            if r.get("name") == "sum_stats" and r.get("max_value") == "1":
                sum_stats = r.get("sum_stats")
                if sum_stats < 1:
                    continue
                if r.get("name") == "stats" and r.get("max_value") == "1":
                    max_value = r.get("max_value")
                    if max_value < 1:
                    continue
                    if r.get("name") == "sum_stats" and r.get("max_value") == "1":
                    sum_stats = r.get("sum_stats")
                    if sum_stats < 1:
                    continue
                    if r.get("name") == "stats" and r.get("max_value") == "1":
                    max_value = r.get("max_value")
                    if max_value < 1:
                    continue
                    if r.get("name") == "sum_stats" and r.get("max_value") == "1":
                    sum_stats = r.get("sum_stats")
                    if sum_stats < 1:
                    continue
                    if r.get("name") == "stats" and r.get("max_value") == "1":
                    max_value = r.get("max_value")
                    if max_value < 1:
                    continue
                    if r.get("name") == "sum_stats" and r.get("max_value") == "1":
                sum_stats = r.get("sum_stats")
                if sum_stats < 1:
                    continue
                if r.get("name") == "stats" and r.get("max_value") == "1":
                max_value = r.get("max_value")
                if max_value < 1:
                continue
            # 输出「列名: 平均=..., 最大=...」
        # 不是数字时跳过行
        return {"rows": rows, "name": r.get("name"), "max_value": max_value, "sum_stats": sum_stats}