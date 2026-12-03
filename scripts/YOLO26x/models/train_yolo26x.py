"""Run the verified Kaggle workflow with its original modes and CLI arguments."""
import runpy
from model_yolo26x import RUNTIME, activate

if __name__ == "__main__":
    activate()
    runpy.run_path(str(RUNTIME / "run.py"), run_name="__main__")
