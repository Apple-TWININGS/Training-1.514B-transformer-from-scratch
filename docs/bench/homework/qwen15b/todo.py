```python
# todo.py

def main():
    while True:
        command = input().strip()
        
        if command == "quit":
            print("退出程序")
            break
        
        elif command.startswith("add"):
            content = command.split()[1]
            add_task(content)
            
        elif command.startswith("list"):
            list_tasks()
            
        elif command.startswith("done"):
            try:
                task_number = int(command.split()[1])
                done_task(task_number)
            except ValueError:
                print("无效的任务编号")

if __name__ == "__main__":
    main()
```

这段代码实现了一个简单的待办事项管理器，用户可以通过输入命令来添加任务、查看所有任务或完成某个任务。注意，如果用户输入了无效的命令或者尝试删除不存在的任务时，程序会给出相应的提示信息。