import importlib.util
import pathlib
import sys
import time

R = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
sys.path.insert(0, str(R))
sys.argv = ["webchat_probe"]

spec = importlib.util.spec_from_file_location("wc", r"D:\my_projects\_dsh_gpu\webchat.py")
wc = importlib.util.module_from_spec(spec)
sys.modules["wc"] = wc
try:
    spec.loader.exec_module(wc)
except SystemExit:
    pass

print("加载 N336S6（走页面同一套 _load）…")
t0 = time.time()
model, bundle, eos = wc._load("N336S6")
print(f"加载完成 {time.time()-t0:.1f}s · eos={eos} · bundle={type(bundle).__name__} · is_gpt500={getattr(model,'is_gpt500',False)}")

t0 = time.time()
try:
    text, meta = wc.generate(model, bundle, "问：你好\n答：", 8, 3, temp=0.0, seed=1, eos_id=eos, rep_penalty=1.0)
    print(f"generate 用时 {time.time()-t0:.1f}s · meta={meta}")
    print("回复:", text[:120])
except Exception as exc:  # noqa: BLE001
    import traceback
    print(f"generate 失败（{time.time()-t0:.1f}s）:", type(exc).__name__, str(exc)[:200])
    traceback.print_exc()
