```python
import csv

def main():
    with open("data.csv", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    if not rows:
        print("没有数值列")
        return

    columns = header
    output_lines = []

    for row in rows:
        if not row:
            continue

        values = []
        for col in columns:
            val = row[col]
            try:
                values.append(float(val))
            except ValueError:
                continue

        if not values:
            output_lines.append(f"没有数值列")
            continue

        avg = sum(values) / len(values)
        max_val = max(values)

        output_lines.append(f"{columns[0]}: 平均={avg:.2f}, 最大={max_val:.2f}")

    print("\n".join(output_lines))

if __name__ == "__main__":
    main()
```
