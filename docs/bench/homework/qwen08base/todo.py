```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# 注释 1：主函数，负责处理用户输入和显示任务列表
def main():
    print("欢迎使用 Python 任务管理工具")
    while True:
        try:
            # 注释 2：判断用户输入是否为空，防止程序崩溃
            if not input():
                print("输入为空，请重新输入")
                continue

            # 注释 3：根据用户输入执行对应操作
            if input().strip() == "list":
                # 显示所有待办事项
                print("待办事项列表:")
                for i, item in enumerate(tasks, 1):
                    print(f"{i}. {item}")
                # 清空待办事项列表
                tasks.clear()
            elif input().strip() == "done":
                # 根据序号删除对应任务
                for i, item in enumerate(tasks, 1):
                    if i == int(input()):
                        tasks.remove(item)
                        print(f"序号 {i} 已删除")
            elif input().strip() == "quit":
                print("程序退出")
                break
            else:
                # 默认输入为 "add"，执行添加操作
                task = input()
                tasks.append(task)
                print(f"已添加任务：{task}")
        except KeyboardInterrupt:
            print("\n程序被用户中断")
            break
        except Exception as e:
            print(f"发生错误：{e}")
            break

# 运行主函数
if __name__ == "__main__":
    main()
```
