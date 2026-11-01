```python
import csv

def process_csv(file_path):
    with open(file_path, mode='r', newline='', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            if not all(isinstance(value, (int, float)) for value in row.values()):
                print("没有数值列")
                return
            column_names = list(row.keys())
            average_values = [round(float(row[name]), 2) for name in column_names]
            max_value = max(average_values)
            min_value = min(average_values)
            print(f"列名: 平均={','.join([f'{name}: {avg}' for name, avg in zip(column_names, average_values)])}, 最大={max_value:.2f}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python stats.py <csv_file>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    process_csv(file_path)
```

这个脚本首先检查文件路径是否正确，然后打开CSV文件并使用`csv.DictReader`来逐行处理数据。对于每一行，它会检查所有值是否都是数字，并且如果发现任何非数字的值，它将打印出“没有数值列”并退出程序。

如果没有错误发生，它会计算每列的平均值和最大值，并以逗号分隔的形式打印出来。注意，这里我们假设所有的列都有相同的名称，所以我们在计算平均值和最大值时都使用了相同的列名。如果你的数据集可能有不同的列名，你可能需要修改这个部分以适应你的具体需求。